import streamlit as st
import os
import sys
import base64
from io import BytesIO
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

import torch
from PIL import Image
from src.model.train import build_model
from src.data.dataset import load_class_names, get_transforms
from src.chatbot.rag import get_medical_rag_chain, ask_medical_question, ask_medical_question_multimodal
from src.explainability.grad_cam import compute_gradcam_heatmap, apply_heatmap_rgb, get_resnet50_target_layer
from src.explainability.wound_area import estimate_wound_area_from_gradcam

st.set_page_config(page_title="Pressure Ulcer AI Assistant", layout="wide")

st.title("🩺 Medical AI: Ulcer Detection & Analysis")
st.markdown("Upload an image of an ulcer to receive a classification prediction and chat with our RAG Medical AI Assistant for treatment guidance.")

# Sidebar for Setup / Dataset Check
st.sidebar.header("System Settings")
data_dir = "data/raw"
if os.path.exists(data_dir) and any(os.scandir(data_dir)):
    st.sidebar.success(f"Dataset found at `{data_dir}`.")
else:
    st.sidebar.error("Dataset not found! Please place images inside `data/raw/` organized by class folders.")

st.sidebar.divider()
st.sidebar.subheader("Local Chatbot (Free / No Billing)")
ollama_model = st.sidebar.text_input(
    "Ollama model (free)",
    value=os.environ.get("OLLAMA_MODEL", "llama3.2:1b"),
)
ollama_base_url = st.sidebar.text_input(
    "Ollama base URL",
    value=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
)
st.sidebar.caption("Heatmap image is only sent to the LLM if you enable multimodal.")
send_heatmap_image = st.sidebar.checkbox(
    "Use heatmap image in LLM (multimodal)",
    value=False,
    help="If your selected Ollama model is vision-capable (e.g., LLaVA/Bakllava), enable this. Otherwise keep it off.",
)

os.environ["OLLAMA_MODEL"] = ollama_model
os.environ["OLLAMA_BASE_URL"] = ollama_base_url

# Model Loading Functions
@st.cache_resource
def load_classification_model():
    model_path = "models/ulcer_resnet_best.pth"
    classes = load_class_names()
    if classes is None:
        return None, False, []
    num_classes = len(classes)
    model = build_model(num_classes)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        model.eval()
        return model, True, classes
    return None, False, classes

@st.cache_resource
def load_chatbot():
    return get_medical_rag_chain()

model, model_loaded, classes = load_classification_model()

# Session state for the detection -> explanation -> chat flow.
# This is intentionally aligned with the multi-step UI plan.
if "detection_status" not in st.session_state:
    st.session_state["detection_status"] = "idle"  # idle | running | done
if "stage_prediction" not in st.session_state:
    st.session_state["stage_prediction"] = ""
if "confidence" not in st.session_state:
    st.session_state["confidence"] = 0.0
if "gradcam_overlay_rgb" not in st.session_state:
    st.session_state["gradcam_overlay_rgb"] = None
if "stage_explanation_text" not in st.session_state:
    st.session_state["stage_explanation_text"] = ""
if "heatmap_overlay_base64" not in st.session_state:
    st.session_state["heatmap_overlay_base64"] = ""
if "wound_area_percent" not in st.session_state:
    st.session_state["wound_area_percent"] = None
if "wound_area_pixels" not in st.session_state:
    st.session_state["wound_area_pixels"] = None
if "wound_area_total_pixels" not in st.session_state:
    st.session_state["wound_area_total_pixels"] = None
if "analysis_frame_width" not in st.session_state:
    st.session_state["analysis_frame_width"] = None
if "analysis_frame_height" not in st.session_state:
    st.session_state["analysis_frame_height"] = None
# Chat state keys for upcoming steps; safe to define early.
if "chat_open" not in st.session_state:
    st.session_state["chat_open"] = False
if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []

if not model_loaded:
    st.warning("⚠️ Machine Learning Model not trained yet. Please run `python src/model/train.py` from the terminal after placing your dataset in `data/raw/`.")

# Main Interface
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. AI Image Analysis")
    uploaded_file = st.file_uploader("Upload Medical Image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
        if (
            st.button(
                "Predict Ulcer Type",
                disabled=(st.session_state.get("detection_status") == "running"),
            )
            and model_loaded
        ):
            # Reset outputs so we only reveal results after everything completes.
            st.session_state["detection_status"] = "running"
            st.session_state["chat_open"] = False
            st.session_state["chat_messages"] = []
            st.session_state["stage_prediction"] = ""
            st.session_state["confidence"] = 0.0
            st.session_state["gradcam_overlay_rgb"] = None
            st.session_state["stage_explanation_text"] = ""
            st.session_state["heatmap_overlay_base64"] = ""
            st.session_state["wound_area_percent"] = None
            st.session_state["wound_area_pixels"] = None
            st.session_state["wound_area_total_pixels"] = None
            st.session_state["analysis_frame_width"] = None
            st.session_state["analysis_frame_height"] = None

            prediction = ""
            confidence = 0.0
            overlay_rgb = None
            overlay_b64 = ""
            answer = ""

            try:
                with st.spinner("Running prediction + Grad-CAM + stage explanation..."):
                    _, val_transforms = get_transforms(224)
                    img_tensor = val_transforms(image).unsqueeze(0)

                    # 1) Predict stage
                    with torch.no_grad():
                        outputs = model(img_tensor)
                        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                        predicted_idx = torch.argmax(probabilities).item()
                        confidence = probabilities[predicted_idx].item() * 100

                    prediction = (
                        classes[predicted_idx]
                        if predicted_idx < len(classes)
                        else f"Class {predicted_idx}"
                    )

                    # 2) Generate Grad-CAM heatmap overlay
                    try:
                        target_layer = get_resnet50_target_layer(model)
                        heatmap, _ = compute_gradcam_heatmap(
                            model,
                            img_tensor,
                            class_idx=predicted_idx,
                            target_layer=target_layer,
                        )
                        area_stats = estimate_wound_area_from_gradcam(heatmap)
                        st.session_state["wound_area_percent"] = float(area_stats["percent"])
                        st.session_state["wound_area_pixels"] = int(area_stats["pixels"])
                        st.session_state["wound_area_total_pixels"] = int(area_stats["total_pixels"])
                        st.session_state["analysis_frame_width"] = int(area_stats["frame_width"])
                        st.session_state["analysis_frame_height"] = int(area_stats["frame_height"])
                        overlay_rgb = apply_heatmap_rgb(image, heatmap, alpha=0.4)

                        # Precompute base64 for future multimodal chat usage.
                        buffer = BytesIO()
                        # `overlay_rgb` is a numpy array (RGB). Convert to PIL first.
                        overlay_pil = Image.fromarray(overlay_rgb.astype("uint8"), mode="RGB")
                        overlay_pil.save(buffer, format="PNG")
                        overlay_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
                    except Exception as e:
                        overlay_rgb = None
                        overlay_b64 = ""
                        st.session_state["wound_area_percent"] = None
                        st.session_state["wound_area_pixels"] = None
                        st.session_state["wound_area_total_pixels"] = None
                        st.session_state["analysis_frame_width"] = None
                        st.session_state["analysis_frame_height"] = None
                        st.warning(f"Could not generate Grad-CAM heatmap: {e}")

                    # 3) Explain stage using RAG (optionally anchored to heatmap focus)
                    stage_pretty = str(prediction).replace("_", " ").strip().title()
                    db = load_chatbot()
                    if overlay_rgb is not None:
                        stage_explain_query = (
                            f"The model predicted '{stage_pretty}'. "
                            "Based on clinical definitions, explain exactly what a "
                            f"{stage_pretty} pressure ulcer is: what tissue is affected, "
                            "typical appearance, and the main risks/complications. "
                            "Then give detailed general care and treatment guidance "
                            "(and what to avoid). "
                            "The Grad-CAM heatmap shown in the UI highlights the region "
                            "the model focused on; interpret that highlighted area as the "
                            "suspected ulcer zone and relate it to the stage features. "
                            "Include a brief safety note that this is AI assistance, not a medical diagnosis."
                        )
                    else:
                        stage_explain_query = (
                            f"The model predicted '{stage_pretty}'. "
                            "Based on clinical definitions, explain exactly what a "
                            f"{stage_pretty} pressure ulcer is: what tissue is affected, "
                            "typical appearance, and the main risks/complications. "
                            "Then give detailed general care and treatment guidance "
                            "(and what to avoid). "
                            "Include a brief safety note that this is AI assistance, not a medical diagnosis."
                        )
                    # Stage explanation: multimodal so the model can reference the heatmap focus.
                    answer = ask_medical_question_multimodal(
                        stage_explain_query,
                        db,
                        stage_prediction=stage_pretty,
                        confidence=float(confidence),
                        stage_explanation_text="",
                        # Many free models (e.g. llama3.2:1b) are text-only.
                        # Keep heatmap image disabled unless the model supports vision.
                        heatmap_overlay_base64=overlay_b64 if send_heatmap_image else "",
                        chat_history=[],
                        wound_area_percent=st.session_state.get("wound_area_percent"),
                        wound_area_pixels=st.session_state.get("wound_area_pixels"),
                        wound_area_total_pixels=st.session_state.get("wound_area_total_pixels"),
                        analysis_frame_width=st.session_state.get("analysis_frame_width"),
                        analysis_frame_height=st.session_state.get("analysis_frame_height"),
                    )

                # Only reveal outputs after the full pipeline completes.
                st.session_state["stage_prediction"] = prediction
                st.session_state["confidence"] = float(confidence)
                st.session_state["gradcam_overlay_rgb"] = overlay_rgb
                st.session_state["heatmap_overlay_base64"] = overlay_b64
                st.session_state["stage_explanation_text"] = answer
                st.session_state["last_prediction"] = prediction  # backward compatible
                st.session_state["detection_status"] = "done"
            except Exception as e:
                st.session_state["detection_status"] = "idle"
                st.warning(f"Could not complete detection pipeline: {e}")

        # Reveal results only after detection is complete.
        if st.session_state.get("detection_status") == "done":
            if st.session_state.get("stage_prediction"):
                st.success(
                    f"**Prediction:** {st.session_state['stage_prediction']} "
                    f"(Confidence: {st.session_state.get('confidence', 0.0):.1f}%)"
                )

            if st.session_state.get("gradcam_overlay_rgb") is not None:
                st.image(
                    st.session_state["gradcam_overlay_rgb"],
                    caption="Grad-CAM heatmap (model focus area)",
                    use_column_width=True,
                )

            if st.session_state.get("stage_explanation_text"):
                st.markdown("### Stage Explanation (using heatmap focus)")
                st.info(st.session_state["stage_explanation_text"])
            wp = st.session_state.get("wound_area_percent")
            if wp is not None and st.session_state.get("wound_area_pixels") is not None:
                fw = st.session_state.get("analysis_frame_width") or 224
                fh = st.session_state.get("analysis_frame_height") or 224
                tot = st.session_state.get("wound_area_total_pixels") or 0
                px = st.session_state.get("wound_area_pixels") or 0
                st.caption(
                    f"**Wound region estimate** ({fw}×{fh} analysis image): ~{wp:.1f}% of frame "
                    f"({px:,} / {tot:,} px, Grad-CAM saliency — not clinical tracing)."
                )

with col2:
    st.subheader("2. Medical AI Assistant")
    st.markdown("Ask questions about treatments, risks, and clinical care based on the Wikipedia medical database.")

    detection_done = st.session_state.get("detection_status") == "done"
    has_prediction = bool(st.session_state.get("stage_prediction"))

    if not (detection_done and has_prediction):
        st.info("Run prediction first to enable the image-referenced chat.")
    else:
        if not st.session_state.get("chat_open"):
            if st.button("Chat further", use_container_width=True):
                st.session_state["chat_open"] = True
                if not st.session_state["chat_messages"]:
                    st.session_state["chat_messages"] = [
                        {
                            "role": "assistant",
                            "content": (
                                "I’ve analyzed the uploaded image (Grad-CAM heatmap) and the predicted ulcer stage. "
                                "Ask me follow-up questions about treatment, risks, and care guidance. "
                                "I’ll use the heatmap + the medical knowledge base to ground my answers. "
                                "Safety note: this is AI assistance, not a medical diagnosis."
                            ),
                        }
                    ]

        if st.session_state.get("chat_open"):
            if st.button("Close chat", use_container_width=True):
                st.session_state["chat_open"] = False
                st.session_state["chat_messages"] = []
                st.rerun()

            for msg in st.session_state.get("chat_messages", []):
                with st.chat_message(msg.get("role", "assistant")):
                    st.markdown(msg.get("content", ""))

            user_chat = st.chat_input("Ask a follow-up (image-referenced)...")
            if user_chat:
                st.session_state["chat_messages"].append({"role": "user", "content": user_chat})

                with st.spinner("Consulting medical knowledge base (multimodal)..."):
                    try:
                        db = load_chatbot()
                        answer = ask_medical_question_multimodal(
                            user_chat,
                            db,
                            stage_prediction=st.session_state.get("stage_prediction", ""),
                            confidence=st.session_state.get("confidence", 0.0),
                            stage_explanation_text=st.session_state.get("stage_explanation_text", ""),
                            heatmap_overlay_base64=(
                                st.session_state.get("heatmap_overlay_base64", "")
                                if send_heatmap_image
                                else ""
                            ),
                            chat_history=st.session_state.get("chat_messages", []),
                            wound_area_percent=st.session_state.get("wound_area_percent"),
                            wound_area_pixels=st.session_state.get("wound_area_pixels"),
                            wound_area_total_pixels=st.session_state.get("wound_area_total_pixels"),
                            analysis_frame_width=st.session_state.get("analysis_frame_width"),
                            analysis_frame_height=st.session_state.get("analysis_frame_height"),
                        )
                    except Exception as e:
                        answer = (
                            "Sorry, I couldn't answer that right now. "
                            "Please ensure Ollama is running and the selected model supports vision. "
                            f"Details: {e}"
                        )

                st.session_state["chat_messages"].append({"role": "assistant", "content": answer})
                st.rerun()
