import os
import io
import base64
from typing import Any, Dict, List, Optional

import sys
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image

# Ensure `src` is importable when running from project root.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.model.train import build_model
from src.data.dataset import load_class_names, get_transforms
from src.explainability.grad_cam import compute_gradcam_heatmap, apply_heatmap_rgb, get_resnet50_target_layer
from src.explainability.wound_area import estimate_wound_area_from_gradcam
from src.chatbot.rag import get_medical_rag_chain, ask_medical_question, ask_medical_question_text_chat


APP_TITLE = "Pressure Ulcer AI (React + FastAPI)"


def _image_bytes_to_pil_rgb(image_bytes: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return img
    except Exception as e:
        raise ValueError(f"Invalid image: {e}") from e


def _overlay_rgb_numpy_to_png_base64(overlay_rgb: Any) -> str:
    """
    Convert overlay numpy array (RGB) -> PNG bytes -> base64 string.
    """
    if overlay_rgb is None:
        return ""
    # overlay_rgb is expected to be numpy array HxWx3.
    overlay_pil = Image.fromarray(overlay_rgb.astype("uint8"), mode="RGB")
    buf = io.BytesIO()
    overlay_pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


class PredictResponse(BaseModel):
    stage_prediction: str
    confidence: float
    heatmap_overlay_png_base64: str
    diagnosis_report_text: str
    wound_area_percent: Optional[float] = None
    wound_area_pixels: Optional[int] = None
    wound_area_total_pixels: Optional[int] = None
    wound_area_cm2: Optional[float] = None
    analysis_frame_width: Optional[int] = None
    analysis_frame_height: Optional[int] = None


class ChatMessage(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str
    stage_prediction: str = ""
    confidence: float = 0.0
    diagnosis_report_text: str = ""
    chat_history: List[ChatMessage] = []
    wound_area_percent: Optional[float] = None
    wound_area_pixels: Optional[int] = None
    wound_area_total_pixels: Optional[int] = None
    wound_area_cm2: Optional[float] = None
    analysis_frame_width: Optional[int] = None
    analysis_frame_height: Optional[int] = None
    heatmap_available: bool = False


class ChatResponse(BaseModel):
    answer_text: str


def build_app() -> FastAPI:
    app = FastAPI(title=APP_TITLE)

    # Allow local dev frontend.
    frontend_origin = os.environ.get("FRONTEND_ORIGIN", "http://localhost:5173")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[frontend_origin],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.on_event("startup")
    def load_models() -> None:
        # Class labels
        classes = load_class_names()
        if not classes:
            raise RuntimeError(
                "Missing class names. Run training or ensure models/class_names.json exists."
            )

        # Classifier model
        model_path = os.environ.get("CLASSIFIER_MODEL_PATH", "models/ulcer_resnet_best.pth")
        if not os.path.exists(model_path):
            raise RuntimeError(f"Classifier weights not found: {model_path}")

        num_classes = len(classes)
        model = build_model(num_classes)
        model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
        model.eval()

        # Knowledge base / vector DB
        db = get_medical_rag_chain()
        if db is None:
            raise RuntimeError(
                "Failed to initialize RAG vector DB. Ensure the Wikipedia PDF exists at "
                "`data/knowledge_base/Pressure ulcer - Wikipedia.pdf`."
            )

        app.state.classes = classes
        app.state.model = model
        app.state.db = db
        _, val_transforms = get_transforms(224)
        app.state.val_transforms = val_transforms

    return app


app = build_app()


@app.post("/api/predict", response_model=PredictResponse)
def predict(
    file: UploadFile = File(...),
) -> PredictResponse:
    if not file:
        raise HTTPException(status_code=400, detail="Image file is required.")

    image_bytes = file.file.read()
    try:
        image = _image_bytes_to_pil_rgb(image_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    model = app.state.model
    classes: List[str] = app.state.classes
    db = app.state.db

    _, val_transforms = get_transforms(224)
    img_tensor = val_transforms(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        predicted_idx = int(torch.argmax(probabilities).item())
        confidence = float(probabilities[predicted_idx].item() * 100)

    stage_prediction = (
        classes[predicted_idx] if predicted_idx < len(classes) else f"Class {predicted_idx}"
    )

    # Grad-CAM overlay + wound-region estimate (same 224×224 analysis frame)
    heatmap_overlay_png_base64 = ""
    wound_area_percent: Optional[float] = None
    wound_area_pixels: Optional[int] = None
    wound_area_total_pixels: Optional[int] = None
    wound_area_cm2: Optional[float] = None
    analysis_frame_width: Optional[int] = None
    analysis_frame_height: Optional[int] = None
    try:
        target_layer = get_resnet50_target_layer(model)
        heatmap, _ = compute_gradcam_heatmap(
            model,
            img_tensor,
            class_idx=predicted_idx,
            target_layer=target_layer,
        )
        area_stats = estimate_wound_area_from_gradcam(heatmap)
        wound_area_percent = float(area_stats["percent"])
        wound_area_pixels = int(area_stats["pixels"])
        wound_area_total_pixels = int(area_stats["total_pixels"])

        # Convert % coverage into approx cm^2 using image DPI metadata (when available).
        # Note: this is approximate and depends on the photo's DPI being correct.
        dpi = image.info.get("dpi")  # often (xdpi, ydpi) for some JPEG/PNG encoders
        if dpi and wound_area_percent is not None:
            try:
                if isinstance(dpi, (tuple, list)) and len(dpi) >= 2:
                    x_dpi = float(dpi[0])
                    y_dpi = float(dpi[1])
                else:
                    x_dpi = float(dpi)
                    y_dpi = float(dpi)

                if x_dpi > 0 and y_dpi > 0:
                    # width_px / dpi gives inches, then convert to cm (1 inch = 2.54 cm)
                    cm_w = (image.size[0] / x_dpi) * 2.54
                    cm_h = (image.size[1] / y_dpi) * 2.54
                    total_cm2 = cm_w * cm_h
                    wound_area_cm2 = total_cm2 * (wound_area_percent / 100.0)
            except Exception:
                wound_area_cm2 = None

        analysis_frame_width = int(area_stats["frame_width"])
        analysis_frame_height = int(area_stats["frame_height"])
        overlay_rgb = apply_heatmap_rgb(image, heatmap, alpha=0.4)
        heatmap_overlay_png_base64 = _overlay_rgb_numpy_to_png_base64(overlay_rgb)
    except Exception:
        # Prediction should still work even if Grad-CAM fails.
        heatmap_overlay_png_base64 = ""

    # Diagnosis report via text-only RAG, anchored with stage + heatmap description.
    # Since we're using llama3.2:1b (text-only), we do not send the image itself.
    stage_pretty = str(stage_prediction).replace("_", " ").strip().title()

    diagnosis_query = (
        f"The AI model identified this as a {stage_pretty} pressure ulcer (confidence {confidence:.1f}%). "
        f"Provide educational information about {stage_pretty} pressure ulcers using this structure:\n\n"
        "## Description\n"
        "What tissue layers are affected and what this stage typically looks like (2-3 sentences).\n\n"
        "## Risks\n"
        "Key complications if the wound is not managed (3-4 bullet points).\n\n"
        "## Care & Treatment\n"
        "General wound care and management principles for this stage (4-5 bullet points).\n\n"
        "## What to Avoid\n"
        "Actions or conditions that worsen this type of wound (2-3 bullet points).\n\n"
        "End with one short note that this is AI-generated educational content, not a substitute for professional assessment."
    )
    diagnosis_report_text = ask_medical_question(diagnosis_query, db)

    if wound_area_percent is not None and wound_area_pixels is not None and wound_area_total_pixels is not None:
        fw = analysis_frame_width or 224
        fh = analysis_frame_height or 224
        diagnosis_report_text = (
            diagnosis_report_text.rstrip()
            + ".\n\n"
            + "## Wound region estimate (analysis image)\n"
            + f"- **Analysis frame:** {fw}×{fh} pixels (same resize as prediction).\n"
            + f"- **Approx. model-attention coverage (Grad-CAM):** ~{wound_area_percent:.1f}% of the frame "
            + f"({wound_area_pixels:,} / {wound_area_total_pixels:,} pixels).\n"
            + (
                f"- **Approx. area in cm² (from image DPI metadata):** ~{wound_area_cm2:.2f} cm².\n"
                if wound_area_cm2 is not None
                else ""
            )
            + "- _Not a clinical wound trace; reflects classifier focus._\n"
        )

    return PredictResponse(
        stage_prediction=stage_prediction,
        confidence=confidence,
        heatmap_overlay_png_base64=heatmap_overlay_png_base64,
        diagnosis_report_text=diagnosis_report_text,
        wound_area_percent=wound_area_percent,
        wound_area_pixels=wound_area_pixels,
        wound_area_total_pixels=wound_area_total_pixels,
        wound_area_cm2=wound_area_cm2,
        analysis_frame_width=analysis_frame_width,
        analysis_frame_height=analysis_frame_height,
    )


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    db = app.state.db
    stage_pretty = str(req.stage_prediction).replace("_", " ").strip().title()

    chat_history = [{"role": m.role, "content": m.content} for m in req.chat_history]
    answer_text = ask_medical_question_text_chat(
        req.message,
        db,
        stage_prediction=stage_pretty,
        confidence=req.confidence,
        diagnosis_report_text=req.diagnosis_report_text,
        chat_history=chat_history,
        wound_area_percent=req.wound_area_percent,
        wound_area_pixels=req.wound_area_pixels,
        wound_area_total_pixels=req.wound_area_total_pixels,
        wound_area_cm2=req.wound_area_cm2,
        analysis_frame_width=req.analysis_frame_width,
        analysis_frame_height=req.analysis_frame_height,
        heatmap_available=req.heatmap_available,
    )
    return ChatResponse(answer_text=answer_text)

