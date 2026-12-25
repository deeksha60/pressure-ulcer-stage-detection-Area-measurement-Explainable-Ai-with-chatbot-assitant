import os
from typing import Any, Dict, List, Optional
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Prefer the dedicated Ollama integration package, but fall back for compatibility.
try:
    from langchain_ollama import ChatOllama
except Exception:  # pragma: no cover
    from langchain_community.chat_models import ChatOllama

try:
    from langchain_core.messages import HumanMessage, SystemMessage
except Exception:  # pragma: no cover
    # Older LangChain setups may expose messages here.
    from langchain.schema import HumanMessage, SystemMessage


ALLOWED_STAGE_KEYWORDS = {
    "1": ["stage 1", "stage1", "category 1", "grade 1", "stage i", "stage-i","stage I","stage1pressure ulcer","stage one",],
    "2": ["stage 2", "stage2", "category 2", "grade 2", "stage ii", "stage-ii","stage II","stage2pressure ulcer","stage two"],
    "3": ["stage 3", "stage3", "category 3", "grade 3", "stage iii", "stage-iii","stage III","stage3pressure ulcer","stage three"],
    "4": ["stage 4", "stage4", "category 4", "grade 4", "stage iv", "stage-iv","stage IV","stage4pressure ulcer","stage four"],
    "unstageable": ["unstageable", "un stageable"],
    "deep tissue pressure injury": ["deep tissue pressure injury", "dtpi", "deep-tissue"],
}

PRESSURE_ULCER_DOMAIN_KEYWORDS = [
    "pressure ulcer","treatment", "skin",
    "tissue", "ulcer", "dressing", "debridement",
    "infection", "necrosis", 
    "nutrition", "healing", "clinical", "care", "nursing", "prevention",
    "food", "diet", "meal", "meals",
    "nutrient", "nutrients", "protein", "calorie", "calories",
    "vitamin", "vitamins", "zinc", "hydration", "water",
    "precaution", "precautions",
    "prevent", "preventing",
    "risk factor", "risk factors",
    "blanchable", "eschar",  "subcutaneous", "dermis",
    "epidermis", "fascia", "hematoma", "exudate", "granulation",
    "pressure injury",
    "bedsore",
    "bed sore",
    "decubitus",
    "wound",
    "stage",
    "reposition",
    "offloading",
    "turning schedule",
    "skin breakdown",  
    "slough",
    "area",
    "percentage",
    "percent",
    "size",
    "coverage","complications","care",
]


def _normalize_text(value: str) -> str:
    # Replace hyphens so tokens like "pressure-ulcer" match keyword lists like
    # "pressure ulcer" after normalization.
    cleaned = (value or "").replace("-", " ")
    return " ".join(cleaned.strip().lower().split())


def _normalize_stage_label(stage_prediction: str) -> str:
    normalized = _normalize_text(stage_prediction)
    if not normalized:
        return ""
    if "unstageable" in normalized:
        return "unstageable"
    if "deep tissue" in normalized or "dtpi" in normalized:
        return "deep tissue pressure injury"
    for digit in ["1", "2", "3", "4"]:
        if f"stage {digit}" in normalized or normalized == digit or f"grade {digit}" in normalized or f"category {digit}" in normalized:
            return digit
    return normalized


def _extract_stage_mentions(text: str) -> List[str]:
    normalized = _normalize_text(text)
    if not normalized:
        return []

    mentions: List[str] = []
    for stage_key, keywords in ALLOWED_STAGE_KEYWORDS.items():
        if any(keyword in normalized for keyword in keywords):
            mentions.append(stage_key)
    return mentions


def _is_pressure_ulcer_topic(query: str) -> bool:
    normalized = _normalize_text(query)
    if not normalized:
        return False
    return any(keyword in normalized for keyword in PRESSURE_ULCER_DOMAIN_KEYWORDS)

def _is_refinement_request(query: str) -> bool:
    """
    Returns True for short follow-ups that refine the previous answer, e.g.:
    "give it in short", "briefly", "summarize", "make it shorter".
    """
    normalized = _normalize_text(query)
    if not normalized:
        return False
    refinement_phrases = [
        "in short",
        "short",
        "brief",
        "briefly",
        "summarize",
        "summary",
        "make it short",
        "make it shorter",
        "shorter",
        "simplify",
        "in simple words",
        "concise",
        "in short lines",
        "short lines",
        "bullet points",
    ]
    if any(phrase in normalized for phrase in refinement_phrases):
        return True
    # Accept common misspellings like "summarixe", "sumarize", etc.
    return "summar" in normalized


def _is_contextual_followup_request(query: str) -> bool:
    """
    Follow-ups that depend on prior context, e.g. "tell me more about this".
    """
    normalized = _normalize_text(query)
    if not normalized:
        return False

    # Location lookup requests (e.g. "where is the hospital") should not be treated
    # as medical escalation questions.
    if "where is" in normalized and "hospital" in normalized:
        return False

    followup_phrases = [
        "give more about this",
        "more about this",
        "tell me more",
        "explain more",
        "elaborate",
        "can you elaborate",
        "more details",
        "expand on this",
        "expand on that",
        "continue",
        "how long",
        "time to heal",
        "time to healing",
        "cure",
        "healing",
        "heal",
        "recovery",
        "recovery time",
        "how long does",
        "when will",
        "how soon",
        "medication",
        "medications",
        "medicine",
        "medicines",
        "drug",
        "drugs",
        "antibiotic",
        "antibiotics",
        "ointment",
        "topical",
        "pain relief",
        "analgesic",
        "pain medication",
        "what medicines",
        "what medication",
        "doctor",
        "see a doctor",
        "see the doctor",
        "medical help",
        "seek medical help",
        "when should i see",
        "when do i need",
        "do i need to go",
        "go to doctor",
        "emergency",
        "urgent",
        "when to seek",
        "when to see",
        "go to hospital",
        "to the hospital",
        "hospital visit",
    ]
    return any(phrase in normalized for phrase in followup_phrases)


def _last_assistant_message(chat_history: List[Dict[str, str]]) -> str:
    for msg in reversed(chat_history or []):
        if (msg.get("role") or "").strip().lower() == "assistant":
            return (msg.get("content") or "").strip()
    return ""


def _recent_chat_for_refinement(chat_history: List[Dict[str, str]], limit: int = 6) -> str:
    """
    Build a compact transcript from recent chat so refinement can summarize
    conversation context instead of repeating a single answer verbatim.
    """
    if not chat_history:
        return ""
    lines: List[str] = []
    for msg in chat_history[-limit:]:
        role = (msg.get("role") or "").strip().lower()
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "assistant":
            lines.append(f"Assistant: {content}")
        elif role == "user":
            lines.append(f"User: {content}")
    return "\n".join(lines).strip()


def _extract_user_provided_text_to_summarize(query: str) -> str:
    """
    If the user writes something like:
      "summarize this\n<big text>"
    extract the <big text> so we can summarize even without chat_history.
    """
    normalized = _normalize_text(query)
    if "summarize" not in normalized and "summary" not in normalized:
        return ""

    raw = (query or "").strip()
    # Heuristic: if there are multiple lines, treat everything after the first line as the content.
    if "\n" in raw:
        first, rest = raw.split("\n", 1)
        if "summar" in _normalize_text(first):
            return rest.strip()
    # If the message includes a colon, treat text after it as the content.
    if ":" in raw and "summar" in normalized:
        return raw.split(":", 1)[1].strip()
    return ""


def _build_refinement_query(query: str, chat_history: List[Dict[str, str]]) -> Optional[str]:
    """
    Build a deterministic "shorten/summarize" instruction.
    Returns None if this is not a refinement request.
    """
    if not _is_refinement_request(query):
        return None

    provided = _extract_user_provided_text_to_summarize(query)
    if provided:
        target = provided
        source_label = "USER PROVIDED CONTENT"
    else:
        target = _recent_chat_for_refinement(chat_history) or _last_assistant_message(chat_history)
        source_label = "RECENT CHAT CONTEXT"

    if not target:
        return None

    return (
        "Summarize the content below.\n"
        "- Output exactly 4 short lines.\n"
        "- No blank lines.\n"
        "- Keep stage/care details if present.\n"
        "- Synthesize the key points; do not copy sentences verbatim.\n"
        "- Do not add new facts.\n"
        f"{source_label}:\n{target}"
    )


def _format_refinement_output(text: str) -> str:
    """
    Enforce compact summary output in exactly 4 non-empty lines.
    """
    raw = (text or "").strip()
    if not raw:
        return raw

    # Normalize bullet styles, remove empty lines.
    lines = []
    for line in raw.splitlines():
        cleaned = line.strip().lstrip("-").strip()
        if cleaned:
            lines.append(cleaned)

    if not lines:
        return raw

    # If the model returned one long paragraph, split by sentence-ish boundaries.
    if len(lines) == 1:
        paragraph = lines[0]
        parts = [p.strip() for p in paragraph.replace("?", ".").replace("!", ".").split(".") if p.strip()]
        if len(parts) > 1:
            lines = parts

    # Keep first 4 items and pad to exactly 4 lines when needed.
    lines = lines[:4]
    while len(lines) < 4:
        lines.append("Not enough detail provided in prior answer.")

    return "\n".join(lines)


_LLM_CACHE: Dict[str, Any] = {}


def _get_ollama_llm(*, temperature: float) -> Any:
    """
    Reuse the same ChatOllama client across requests to reduce overhead.
    """
    ollama_model = os.environ.get("OLLAMA_MODEL", "llama3.2:1b")
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    cache_key = f"{ollama_model}||{base_url}||{temperature}"
    cached = _LLM_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        llm = ChatOllama(model=ollama_model, temperature=temperature, base_url=base_url)
    except TypeError:
        llm = ChatOllama(model=ollama_model, temperature=temperature)

    _LLM_CACHE[cache_key] = llm
    return llm


def _topic_allowed_with_history(query: str, chat_history: List[Dict[str, str]]) -> bool:
    """
    Allow on-topic questions directly. Also allow refinement requests if recent
    conversation contains on-topic content.
    """
    if _is_allowed_global_stage_question(query):
        return True
    if _is_pressure_ulcer_topic(query):
        return True
    if not (_is_refinement_request(query) or _is_contextual_followup_request(query)):
        return False

    recent = chat_history[-6:] if chat_history else []
    for msg in reversed(recent):
        content = _normalize_text(msg.get("content") or "")
        if not content:
            continue
        if _is_pressure_ulcer_topic(content):
            return True
    return False


def _is_allowed_global_stage_question(query: str) -> bool:
    """
    Allow only a narrow set of non-predicted-stage global stage questions.
    """
    q = _normalize_text(query)
    if not q:
        return False
    allowed_patterns = [
        "what are the stages of pressure ulcer",
        "what are the stages of pressure ulcers",
        "stages of pressure ulcer",
        "pressure ulcer stages",
        "how many stages are there",
        "how many stages",
        "which is the most dangerous stage",
        "which is the most severe stage",
        "most dangerous stage",
        "most severe stage",
    ]
    return any(p in q for p in allowed_patterns)


def _get_global_stage_answer(query: str, stage_prediction: str = "") -> Optional[str]:
    """
    Deterministic answers for allowed global stage questions.
    """
    q = _normalize_text(query)
    if not q:
        return None

    predicted_stage = _normalize_stage_label(stage_prediction)
    predicted_line = (
        f"Predicted stage for this case: Stage {predicted_stage}."
        if predicted_stage in {"1", "2", "3", "4"}
        else ""
    )

    if any(p in q for p in ["how many stages are there", "how many stages"]):
        return "There are 4 stages of pressure ulcers: Stage 1, Stage 2, Stage 3, and Stage 4."

    if any(
        p in q
        for p in [
            "what are the stages",
            "stages of pressure ulcer",
            "pressure ulcer stages",
        ]
    ):
        base = "Stage 1, Stage 2, Stage 3, Stage 4."
        return f"{base}\n{predicted_line}".strip()

    if any(p in q for p in ["most dangerous stage", "most severe stage"]):
        return "Stage 4 is generally the most severe stage of pressure ulcer."

    return None


CANONICAL_PRESSURE_ULCER_BEDSORES_DEFINITION = (
    "pressure ulcer, also known as bedsores (because they commonly occur in people who remain "
    "in bed for long periods without moving). When a person lies in the same position for a long "
    "time, continuous pressure is applied to certain body areas such as the lower back, heels, and hips."
)


def _is_canonical_pu_bedsore_definition_query(query: str) -> bool:
    """
    Exact definitional questions only — same answer for PU and bedsores, no stage framing.
    """
    q = _normalize_text(query).rstrip("?.!")
    if not q:
        return False
    if _extract_stage_mentions(query) or _is_allowed_global_stage_question(query):
        return False
    allowed_exact = {
        "what is pressure ulcer",
        "what is a pressure ulcer",
        "what are pressure ulcers",
        "what is pressure injury",
        "what are pressure injuries",
        "what is bedsore",
        "what is a bedsore",
        "what are bedsores",
        "what is bed sore",
        "what are bed sores",
        "define pressure ulcer",
        "define bedsore",
        "define pressure injury",
    }
    return q in allowed_exact


def _get_canonical_pu_bedsore_definition_answer(query: str, stage_prediction: str = "") -> Optional[str]:
    if not _is_canonical_pu_bedsore_definition_query(query):
        return None
    text = CANONICAL_PRESSURE_ULCER_BEDSORES_DEFINITION
    predicted = _normalize_stage_label(stage_prediction)
    if predicted in {"1", "2", "3", "4"}:
        text = f"{text}\n\nFor this uploaded image, predicted stage: {predicted}."
    return text


def _is_general_pressure_ulcer_bedsore_query(query: str) -> bool:
    """
    True when the user asks generally what pressure ulcers / bedsores are,
    not for stage-specific care for the predicted stage.
    """
    q = _normalize_text(query)
    if not q:
        return False
    has_topic = any(
        t in q
        for t in (
            "pressure ulcer",
            "pressure ulcers",
            "pressure injury",
            "pressure injuries",
            "bedsore",
            "bedsores",
            "bed sore",
            "decubitus",
            "wound",
            "wounds",
        )
    )
    if not has_topic:
        return False
    if _extract_stage_mentions(query):
        return False
    if _is_allowed_global_stage_question(query):
        return False

    general_patterns = (
        "what is",
        "what are",
        "define",
        "meaning of",
        "tell me about",
        "explain",
        "difference between",
        "about pressure",
        "about bedsore",
        "general",
        "why do",
        "how does",
    )
    if any(p in q for p in general_patterns):
        return True
    if q in (
        "pressure ulcer",
        "pressure ulcers",
        "pressure injury",
        "bedsore",
        "bedsores",
        "bed sore",
        "decubitus",
        "wound",
        "wounds",
    ):
        return True
    return False


def _is_color_question(query: str) -> bool:
    """
    Narrow questions asking only about wound color/appearance shade.
    """
    q = _normalize_text(query)
    if not q:
        return False
    if "color" in q or "colour" in q:
        return True
    phrases = [
        "wound bed color",
        "wound bed colour",
        "color of the wound",
        "colour of the wound",
        "what is the color",
        "what is the colour",
    ]
    return any(p in q for p in phrases)


def _stage_color_description(stage_prediction: str) -> str:
    """
    Deterministic color description per stage, used when the user asks only
    about wound color. This keeps answers short and avoids pulling in full
    stage descriptions.
    """
    sp_raw = (stage_prediction or "").strip()
    sp_norm = _normalize_stage_label(sp_raw)

    if sp_norm == "1":
        return (
            "For Stage 1, the skin is intact but shows non-blanchable redness "
            "compared with the surrounding skin tone."
        )
    if sp_norm == "2":
        return (
            "For Stage 2, the wound bed is typically pink to red and may look like "
            "a shallow open sore or a clear/serous fluid–filled blister."
        )
    if sp_norm == "3":
        return (
            "For Stage 3, the wound bed often shows red granulation tissue and/or "
            "yellow-tan slough within a deeper crater."
        )
    if sp_norm == "4":
        return (
            "For Stage 4, the wound bed may include pale or red tissue with areas of "
            "yellow slough or black/brown necrotic eschar and exposed deeper structures."
        )
    return (
        "Wound bed color varies by stage, but commonly ranges from red/pink granulation "
        "tissue to yellow slough or darker necrotic areas."
    )

def _stage_mismatch_response(stage_prediction: str, mentioned_stages: List[str]) -> str:
    predicted_stage = _normalize_stage_label(stage_prediction)
    asked = ", ".join(mentioned_stages) if mentioned_stages else "a different stage"
    return (
        f"I can only answer questions for the predicted ulcer stage ({predicted_stage or 'Unknown'}). "
        f"You asked about {asked}. Please ask about the predicted stage only."
    )


def _enforce_stage_scope_or_refuse(query: str, stage_prediction: str) -> Optional[str]:
    """
    If the user explicitly asks about a stage different from the predicted stage,
    refuse. If no stage is mentioned, allow (and the prompt will default to
    predicted-stage guidance).
    """
    predicted_stage = _normalize_stage_label(stage_prediction)
    if not predicted_stage:
        return None

    # Allow specific global stage taxonomy/severity questions.
    if _is_allowed_global_stage_question(query):
        return None

    mentioned = _extract_stage_mentions(query)
    if not mentioned:
        return None

    if all(stage == predicted_stage for stage in mentioned):
        return None

    return _stage_mismatch_response(stage_prediction, mentioned)


def _build_stage_scope_instruction(query: str, stage_prediction: str) -> Optional[str]:
    predicted_stage = _normalize_stage_label(stage_prediction)
    if not predicted_stage:
        return None

    normalized_query = _normalize_text(query)
    if _is_allowed_global_stage_question(query):
        return (
            "The user asked one of the allowed global stage questions. "
            "Answer concisely about stage taxonomy/severity (as asked), then add one short line "
            f"connecting back to predicted stage {predicted_stage}."
        )

    if _is_general_pressure_ulcer_bedsore_query(query):
        return (
            "The user asked a general question about pressure ulcers or bedsores. "
            "Answer with general educational information only: what they are, common causes, "
            "that bedsores are also called pressure injuries/ulcers, typical risk factors. "
            "Do NOT describe or frame the answer as if it were only about the predicted stage "
            "(e.g. do not give a full Stage 3-only description unless the question is stage-specific). "
            f"At the end, add one short line: For this uploaded image, predicted stage: {predicted_stage}."
        )

    mentioned_stages = _extract_stage_mentions(query)
    if not mentioned_stages:
        return (
            f"No explicit stage was requested. Treat the question as being about predicted stage {predicted_stage} only. "
            f"Answer strictly for stage {predicted_stage}."
        )

    if all(stage == predicted_stage for stage in mentioned_stages):
        return (
            f"The question explicitly matches predicted stage {predicted_stage}. "
            f"Answer strictly for stage {predicted_stage}."
        )

    return (
        f"Stage mismatch: user asked about stage(s) {', '.join(mentioned_stages)} but predicted stage is {predicted_stage}. "
        "Do not provide cross-stage guidance. Respond with a short refusal asking the user to ask about the predicted stage only."
    )


def _topic_refusal_response() -> str:
    return (
        "I can only answer questions related to pressure-ulcer staging, wound features, and care guidance from the medical knowledge base. "
        "Please ask a pressure-ulcer-related question."
    )


def _llm_unavailable_response() -> str:
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.environ.get("OLLAMA_MODEL", "llama3.2:1b")
    return (
        "LLM is currently unavailable (cannot connect to Ollama). "
        f"Expected at `{base_url}` with model `{model}`. "
        "Please start Ollama and try again. AI assistance, not a diagnosis."
    )


def _basic_stage_education_report(stage_key: str) -> str:
    """
    Fallback report used when Ollama/LLM is unreachable.
    Keeps the same headers your app expects from RAG.
    """
    stage_key = (stage_key or "").strip()
    stage_key = "1" if stage_key == "stage_1" else stage_key
    stage_key = "2" if stage_key == "stage_2" else stage_key
    stage_key = "3" if stage_key == "stage_3" else stage_key
    stage_key = "4" if stage_key == "stage_4" else stage_key

    sp = stage_key if stage_key in {"1", "2", "3", "4"} else "Unknown"

    if sp == "1":
        desc = "Non-blanchable redness over a bony prominence; skin is intact."
        risks = ["Progression to deeper tissue injury if pressure continues", "Skin irritation may worsen", "Increased risk of infection if open areas develop"]
        care = ["Reduce pressure (turning/repositioning and offloading)", "Keep skin clean and dry; use protective barriers", "Support nutrition/hydration and monitor skin changes"]
        avoid = ["Prolonged direct pressure", "Rubbing or aggressive debridement of intact skin", "Waiting for redness to resolve without reassessment"]
    elif sp == "2":
        desc = "Partial-thickness skin loss; may appear as a shallow open ulcer or intact/blister-like skin changes."
        risks = ["Worsening/deeper injury if pressure is not redistributed", "Infection risk increases as tissue breaks down", "Delayed healing with poor nutrition or moisture damage"]
        care = ["Redistribute pressure/offload the area", "Use appropriate non-stripping dressings and protect from moisture", "Assess frequently and address pain, mobility, and nutrition/hydration"]
        avoid = ["Do not leave the area in persistent pressure", "Avoid harsh cleansers or excessive friction", "Avoid ignoring signs of infection or increasing drainage"]
    elif sp == "3":
        desc = "Full-thickness tissue loss; subcutaneous tissue may be visible; depth varies by location."
        risks = ["Higher infection risk", "Delayed healing if pressure continues", "Potential progression to exposed deeper structures if not managed"]
        care = ["Maintain strict pressure redistribution/offloading", "Clean and dress appropriately; follow wound care plan", "Support nutrition/hydration and monitor for complications (infection/odor/drainage)"]
        avoid = ["Avoid ongoing pressure or shear", "Avoid letting necrotic tissue remain unmanaged", "Do not delay escalation if infection is suspected"]
    else:  # sp == "4"
        desc = "Full-thickness tissue loss with exposed bone/tendon or deeper structures (varies by location)."
        risks = ["Severe infection risk", "Delayed healing and major complications", "Possible need for surgical management"]
        care = ["Urgent clinical assessment and structured wound-care plan", "Appropriate dressings and meticulous infection monitoring", "Aggressive offloading/positioning and optimize nutrition/hydration"]
        avoid = ["Avoid delay in care escalation", "Avoid persistent pressure/shear", "Avoid managing severe wounds without professional supervision"]

    return (
        f"## Description\n{desc}\n\n"
        f"## Risks\n" + "\n".join([f"- {r}" for r in risks]) + "\n\n"
        f"## Care & Treatment\n" + "\n".join([f"- {c}" for c in care]) + "\n\n"
        f"## What to Avoid\n" + "\n".join([f"- {a}" for a in avoid]) + "\n\n"
        "End with one short note that this is AI-generated educational content, not a substitute for professional assessment."
    )


def _is_assistant_identity_question(query: str) -> bool:
    """Meta questions about the chatbot itself (not medical content)."""
    q = _normalize_text(query)
    if not q:
        return False
    patterns = (
        "who are you",
        "who are u",
        "whats your name",
        "what's your name",
        "what is your name",
        "what are you",
        "what is your work",
        "what is your job",
        "what do you do",
        "what will you do",
        "what will u do",
        "what are you going to do",
        "introduce yourself",
        "tell me about yourself",
        "are you a doctor",
        "are you an ai",
        "are you ai",
        "are you a bot",
        "are you human",
        "what can you do",
        "how do you work",
        "what will you do",
    )
    return any(p in q for p in patterns)


def _assistant_identity_response() -> str:
    return (
        "I'm an AI clinical assistant for this pressure-ulcer app. I help with educational "
        "information on staging, wound features, treatment principles, and care guidance using "
        "the medical knowledge base. I'm not a doctor and this isn't a diagnosis—ask about your "
        "predicted stage, precautions, risks, or wound care."
    )


def _is_why_prediction_explanation_question(query: str) -> bool:
    """
    User asks why the model predicted / detected a given stage (not general stage education).
    """
    q = _normalize_text(query)
    if not q:
        return False

    model_triggers = (
        "detect",
        "detection",
        "classif",
        "classify",
        "predict",
        "prediction",
        "pick",
        "chose",
        "choose",
        "say this",
        "this as",
        "say it",
        "said",
        "model",
        "classifier",
        "resnet",
    )

    # Direct "why" / "reason" questions.
    if "why" in q or "how come" in q or "reason" in q:
        if any(t in q for t in model_triggers) or ("stage" in q and any(x in q for x in ("you", "ai", "it", "this image", "image", "photo", "upload"))):
            return True

    # Comparison reasoning: "compare with other stages", "why not stage 1", etc.
    compare_triggers = (
        "compare",
        "comparison",
        "other stages",
        "other stage",
        "why not",
        "why dont",
        "why doesn't",
        "vs",
        "versus",
        "difference between",
        "distinguish",
    )
    # If user asks to compare stages (explicitly or implicitly), route to XAI comparison.
    if ("compare" in q or "comparison" in q or any(t in q for t in compare_triggers)) and "stage" in q:
        return True

    # Fallback: stage + model context.
    if "stage" in q and any(x in q for x in ("model", "ai", "it", "this image", "image", "photo", "upload")) and any(t in q for t in model_triggers):
        return True

    return False


def _explain_why_stage_was_predicted(
    stage_prediction: str,
    confidence: float,
    *,
    has_gradcam: bool = False,
) -> str:
    sp_raw = stage_prediction or "Unknown"
    sp = sp_raw.replace("_", " ").strip().title()
    cf = float(confidence) if confidence is not None else 0.0

    gradcam_note = ""
    if has_gradcam:
        gradcam_note = (
            "\n\nThe **Grad-CAM heatmap** shows roughly **where the model focused** "
            "(model attention, not a precise clinical wound outline)."
        )

    # Keep wording simple and cautious: Grad-CAM indicates where the classifier looked.
    observed = []
    why_not = []

    normalized = _normalize_stage_label(sp_raw)
    if normalized == "1":
        observed = [
            "Superficial skin changes (non-blanchable redness patterns)",
            "More attention to intact skin regions rather than a deep open wound",
        ]
        why_not = [
            "Not strongly matching features of a shallow ulcer/blister (Stage 2)",
            "Not strongly matching signs of deeper tissue loss (Stage 3) or exposed bone (Stage 4)",
        ]
    elif normalized == "2":
        observed = [
            "Surface-level wound appearance (shallow depth patterns)",
            "Pink/red wound-bed like texture in the highlighted regions",
            "Possible blister-like or superficial partial-thickness appearance",
            "Less emphasis on deep structures in the highlighted regions",
        ]
        why_not = [
            "Did not strongly focus on features typical of deeper tissue loss (Stage 3)",
            "Did not strongly focus on exposed bone/tendon patterns typical of Stage 4",
        ]
    elif normalized == "3":
        observed = [
            "Full-thickness tissue loss patterns (deeper open sore appearance)",
            "Attention to regions that look like subcutaneous involvement (but without clear bone/tendon emphasis)",
            "Possible irregular cavity/pocket-like appearance in the highlighted region",
        ]
        why_not = [
            "Not strongly matching exposed bone/tendon visibility typical of Stage 4",
            "Not strongly matching shallow partial-thickness patterns typical of Stage 2",
        ]
    elif normalized == "4":
        observed = [
            "Deep, full-thickness crater-like appearance emphasis",
            "Attention to regions that resemble exposed deeper tissues",
            "Stronger focus on patterns consistent with the most severe presentation",
        ]
        why_not = [
            "Not strongly matching the less severe pattern set typical of Stage 3 (no clear exposed bone/tendon emphasis)",
        ]
    else:
        observed = ["The model focused on image regions that correlate with the predicted stage in training data."]
        why_not = ["The model did not focus as strongly on features associated with other stages in training data."]

    observed_lines = "\n".join([f"- {item}" for item in observed])
    why_not_lines = "\n".join([f"- {item}" for item in why_not])

    # Output in the requested style.
    return (
        "**What the Model Observed (XAI explanation)**\n"
        "The model focused on areas of the image that match these surface-level cues:\n"
        f"{observed_lines}"
        f"\n\n**Why Not Other Stages (comparison reasoning)**\n"
        f"{why_not_lines}"
        "\n\n**Because** the app uses a trained neural network (ResNet) classifier: it converts your image into scores for "
        "Stage 1-4 and picks the highest-scoring stage (softmax)."
        f"\n\n**Confidence**\n- Predicted stage: {sp}\n- Confidence: {cf:.1f}%"
        + gradcam_note
    )


def _is_stage_pair_comparison_query(query: str) -> bool:
    """
    "Compare stage X with other stages" queries should return a deterministic
    PDF-style comparison (not the XAI narrative).
    """
    q = _normalize_text(query)
    if not q:
        return False
    if "compare" not in q:
        return False

    # Handle both "stage" and "stages" forms and common phrasing like
    # "compare this stages with other stages".
    has_stage_term = ("stage" in q) or ("stages" in q)
    has_comparison_context = (
        "other stage" in q
        or "other stages" in q
        or "vs" in q
        or "versus" in q
        or "comparison" in q
    )
    return has_stage_term and has_comparison_context


def _stage_pair_easy_bullets(stage_a: int, stage_b: int) -> str:
    """
    Returns a single bullet for a pair, written as "Stage A vs Stage B: ...".
    """
    def stage_name(n: int) -> str:
        return f"Stage {n}"

    # Bullet logic (pairwise differences) - aligned with common clinical definitions.
    if {stage_a, stage_b} == {1, 2}:
        if stage_a == 1:
            return "• Stage 1 vs Stage 2: Stage 1 has intact skin with redness, while Stage 2 has partial thickness skin loss and may appear as a blister or shallow wound."
        return "• Stage 2 vs Stage 1: Stage 2 has partial thickness skin loss (shallow ulcer/blister) while Stage 1 is intact skin with redness."
    if {stage_a, stage_b} == {2, 3}:
        if stage_a == 2:
            return "• Stage 2 vs Stage 3: Stage 2 is shallow and does not show fat, while Stage 3 is deeper and fat tissue may be visible."
        return "• Stage 3 vs Stage 2: Stage 3 is deeper with full-thickness loss (fat may be visible), while Stage 2 is superficial partial-thickness loss."
    if {stage_a, stage_b} == {3, 4}:
        if stage_a == 3:
            return "• Stage 3 vs Stage 4: Stage 3 does not expose bone or muscle, while Stage 4 exposes bone, tendon, or muscle."
        return "• Stage 4 vs Stage 3: Stage 4 has full-thickness loss with exposed bone/tendon/muscle, while Stage 3 has deeper tissue loss without exposed bone/tendon."
    if {stage_a, stage_b} == {1, 3}:
        if stage_a == 1:
            return "• Stage 1 vs Stage 3: Stage 1 is intact skin with non-blanchable redness, while Stage 3 has full-thickness tissue loss and subcutaneous fat may be visible."
        return "• Stage 3 vs Stage 1: Stage 3 is full-thickness tissue loss (fat may be visible) while Stage 1 is intact skin with redness."
    if {stage_a, stage_b} == {2, 4}:
        if stage_a == 2:
            return "• Stage 2 vs Stage 4: Stage 2 is superficial partial-thickness loss, while Stage 4 is severe deep full-thickness loss with exposed bone/tendon/muscle."
        return "• Stage 4 vs Stage 2: Stage 4 is severe deep full-thickness loss with exposed bone/tendon/muscle, while Stage 2 is superficial partial-thickness loss."
    if {stage_a, stage_b} == {1, 4}:
        if stage_a == 1:
            return "• Stage 1 vs Stage 4: Stage 1 is mild and potentially reversible, while Stage 4 is severe, deep, and may require surgery."
        return "• Stage 4 vs Stage 1: Stage 4 is severe and deep (may require surgery), while Stage 1 is mild and potentially reversible."

    # Fallback (should not happen)
    return f"• Stage {stage_a} vs Stage {stage_b}: Comparison not available for this pair."


def _stage_specific_comparison_easy_response(
    query: str,
    stage_prediction: str,
    confidence: float,
) -> str:
    """
    If user asks about a specific stage (e.g. stage 2), compare it with the
    other three stages (3 bullets). If no stage is mentioned, use predicted stage.
    """
    sp_raw = stage_prediction or "Unknown"
    predicted = _normalize_stage_label(sp_raw)
    target_stages = _extract_stage_mentions(query)
    target_stage = target_stages[0] if target_stages else predicted
    try:
        target_int = int(target_stage)
    except Exception:
        target_int = 0

    cf = float(confidence) if confidence is not None else 0.0
    sp_pretty = (sp_raw or "Unknown").replace("_", " ").strip().title()

    if target_int not in {1, 2, 3, 4}:
        # If we can't parse target stage, fall back to the original 4-bullet overview.
        bullets = (
            "Stage Comparison (Easy Understanding)\n\n"
            "• Stage 1 vs Stage 2: Stage 1 has intact skin with redness, while Stage 2 has partial thickness skin loss and may appear as a blister or shallow wound.\n"
            "• Stage 2 vs Stage 3: Stage 2 is shallow and does not show fat, while Stage 3 is deeper and fat tissue may be visible.\n"
            "• Stage 3 vs Stage 4: Stage 3 does not expose bone or muscle, while Stage 4 exposes bone, tendon, or muscle.\n"
            "• Stage 1 vs Stage 4: Stage 1 is mild and potentially reversible, while Stage 4 is severe, deep, and may require surgery."
        )
        return f"{bullets}\n\nPredicted stage for this upload: {sp_pretty} (confidence {cf:.1f}%)."

    others = [1, 2, 3, 4]
    others.remove(target_int)

    # Order bullets so that for smaller-numbered "other" stages, we match the format
    # "Stage {other} vs Stage {target}".
    bullets_list: List[str] = []
    for other in sorted(others):
        if other < target_int:
            bullets_list.append(_stage_pair_easy_bullets(other, target_int))
        else:
            bullets_list.append(_stage_pair_easy_bullets(target_int, other))

    header = "Stage Comparison (Easy Understanding)\n\n"
    body = "\n".join(bullets_list)
    return (
        f"{header}{body}\n\n"
        f"Predicted stage for this upload: {sp_pretty} (confidence {cf:.1f}%)."
    )


def _is_wound_area_question(query: str) -> bool:
    q = _normalize_text(query)
    if not q:
        return False
    if not any(
        x in q
        for x in (
            "area",
            "percentage",
            "percent",
            "%",
            "how big",
            "size",
            "coverage",
            "proportion",
            "fraction",
            "how much",
            "how many",
            "how large",
            "how small",
            "how much area",
            "how much coverage",
            "how much size",
        )
    ):
        return False
    return any(
        x in q
        for x in (
            "wound",
            "ulcer",
            "bedsore",
            "bed sore",
            "pressure injury",
            "lesion",
            "image",
            "photo",
            "picture",
            "upload",
            "heatmap",
            "grad",
            "cam",
            "model",
            "prediction",
        )
    )

def _is_doctor_recommendation_query(query: str) -> bool:
    q = _normalize_text(query)
    return any(x in q for x in [
        "doctor", "hospital", "clinic",
        "where should i go", "suggest doctor",
        "recommend doctor", "nearby doctor"
    ])
def _doctor_recommendation_response(stage_prediction: str = "") -> str:
    stage = _normalize_stage_label(stage_prediction)

    base = (
        "For pressure ulcer treatment, you should consult:\n"
        "- Wound care specialist\n"
        "- Dermatologist\n"
        "- General physician\n"
    )

    if stage in {"3", "4"}:
        base += "\n⚠️ Severe stage detected. Visit a hospital immediately.\n"

    return base + "\nAI assistance, not a diagnosis."
def _format_wound_area_response(
    percent: float,
    pixels: int,
    total: int,
    frame_h: int,
    frame_w: int,
    wound_area_cm2: Optional[float] = None,
) -> str:
    prefix = (
        f"Using the same image as for prediction (analysis size **{frame_w}x{frame_h}** pixels), "
        f"the model-attention region from Grad-CAM covers about **{percent:.1f}%** of that frame "
        f"- roughly **{pixels:,}** pixels out of **{total:,}**.\n\n"
    )
    cm2_part = (
        f"Approx. wound region area (from image DPI metadata): ~{float(wound_area_cm2):.2f} cm^2.\n\n"
        if wound_area_cm2 is not None
        else ""
    )
    suffix = (
        "This shows where the classifier focused; it is **not** a precise clinical wound outline. "
        "AI assistance, not a diagnosis."
    )
    return prefix + cm2_part + suffix


def _wound_area_unavailable_response() -> str:
    return (
        "Wound area could not be calculated because the saliency map was not available for this analysis. "
        "Please run prediction again on the image. AI assistance, not a diagnosis."
    )

def initialize_vector_db():
    pdf_path = "data/knowledge_base/Pressure_ulcer_rag_clean_dataset.pdf"
    persist_directory = "data/knowledge_base/chroma_db"
    
    # We use MiniLM for fast local embeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    if os.path.exists(persist_directory):
        print("Loading existing Vector Database...")
        db = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
        return db
        
    print(f"Loading knowledge document from {pdf_path}...")
    try:
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
    except Exception as e:
        print(f"Error loading PDF: {e}")
        return None
        
    print("Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)
    
    print("Creating vector database embeddings...")
    db = Chroma.from_documents(texts, embeddings, persist_directory=persist_directory)
    print("Vector DB initialized successfully.")
    
    return db

def ask_medical_question(query, db):
    """
    Simple RAG: retrieve relevant chunks from the vector DB,
    build a prompt with context, and send to a local Ollama LLM.
    """
    if db is None:
        raise ValueError("Vector database (Chroma) is not initialized.")

    if _is_assistant_identity_question(query):
        return _assistant_identity_response()
    if _is_doctor_recommendation_query(query):
        return _doctor_recommendation_response(stage_prediction)
        
    global_stage_answer = _get_global_stage_answer(query)
    if global_stage_answer:
        return global_stage_answer

    canonical_pu = _get_canonical_pu_bedsore_definition_answer(query)
    if canonical_pu:
        return canonical_pu

    if not _is_pressure_ulcer_topic(query):
        return _topic_refusal_response()

    # Fast path: if user pasted text and asked to summarize, do not retrieve.
    refinement_query = _build_refinement_query(query, [])
    if refinement_query:
        context = ""
    else:
        # Retrieve top 3 relevant documents
        docs = db.similarity_search(query, k=3)
        context = "\n\n".join([doc.page_content for doc in docs])
    
    system = SystemMessage(content=(
        "You are a medical education assistant for a wound-care training platform. "
        "Your job is to provide factual, educational information about pressure ulcer stages "
        "to help nursing students and caregivers understand wound characteristics and general care principles. "
        "Always respond with structured, factual educational content. "
        "If the user asks a non-pressure-ulcer question, refuse briefly."
    ))

    task_text = refinement_query or query
    human = HumanMessage(
        content=(
            "Using the reference material below, provide educational information.\n\n"
            f"REFERENCE MATERIAL:\n{context or 'None.'}\n\n"
            f"TASK:\n{task_text}"
        )
    )

    llm = _get_ollama_llm(temperature=0.2)
    try:
        response = llm.invoke([system, human])
        response_text = getattr(response, "content", str(response))
    except Exception:
        # Fallback: if the query contains an explicit stage, return a basic
        # stage educational report so /api/predict doesn't fail hard.
        mentioned = _extract_stage_mentions(query)
        if mentioned:
            return _basic_stage_education_report(mentioned[0])
        return _llm_unavailable_response()
    if refinement_query:
        return _format_refinement_output(response_text)
    return response_text

def ask_medical_question_multimodal(
    query: str,
    db: Any,
    *,
    stage_prediction: str = "",
    confidence: float = 0.0,
    stage_explanation_text: str = "",
    heatmap_overlay_base64: str = "",
    chat_history: Optional[List[Dict[str, str]]] = None,
    wound_area_percent: Optional[float] = None,
    wound_area_pixels: Optional[int] = None,
    wound_area_total_pixels: Optional[int] = None,
    wound_area_cm2: Optional[float] = None,
    analysis_frame_height: Optional[int] = None,
    analysis_frame_width: Optional[int] = None,
):
    """
    Multimodal RAG:
    - Retrieve relevant PDF chunks from Chroma.
    - Pass the Grad-CAM overlay image + a text prompt to a vision-capable Ollama model.
    - Ground the response in retrieved chunks and include stage + conversation history.
    """
    if db is None:
        raise ValueError("Vector database (Chroma) is not initialized.")

    if _is_assistant_identity_question(query):
        return _assistant_identity_response()
    
    if _is_doctor_recommendation_query(query):
        return _doctor_recommendation_response(stage_prediction)
    # Short-circuit for stage-comparison and color-only questions before global answers.
    if _is_why_prediction_explanation_question(query):
        if _is_stage_pair_comparison_query(query):
            return _stage_specific_comparison_easy_response(query, stage_prediction, confidence)
        return _explain_why_stage_was_predicted(
            stage_prediction,
            confidence,
            has_gradcam=bool((heatmap_overlay_base64 or "").strip()),
        )

    if _is_color_question(query):
        return _stage_color_description(stage_prediction)

    global_stage_answer = _get_global_stage_answer(query, stage_prediction)
    if global_stage_answer:
        return global_stage_answer

    canonical_pu = _get_canonical_pu_bedsore_definition_answer(query, stage_prediction)
    if canonical_pu:
        return canonical_pu

    if _is_wound_area_question(query):
        if (
            wound_area_percent is not None
            and wound_area_pixels is not None
            and wound_area_total_pixels is not None
            and (analysis_frame_height or 0) > 0
            and (analysis_frame_width or 0) > 0
        ):
            return _format_wound_area_response(
                float(wound_area_percent),
                int(wound_area_pixels),
                int(wound_area_total_pixels),
                int(analysis_frame_height or 224),
                int(analysis_frame_width or 224),
                wound_area_cm2=wound_area_cm2,
            )
        return _wound_area_unavailable_response()

    chat_history = chat_history or []
    if not _topic_allowed_with_history(query, chat_history):
        return _topic_refusal_response()

    stage_mismatch = _enforce_stage_scope_or_refuse(query, stage_prediction)
    if stage_mismatch:
        return stage_mismatch

    # Avoid duplicating the user's latest message in the "CHAT HISTORY" section.
    trimmed_history = list(chat_history)
    if trimmed_history and trimmed_history[-1].get("role") == "user" and trimmed_history[-1].get("content") == query:
        trimmed_history = trimmed_history[:-1]

    history_lines: List[str] = []
    for msg in trimmed_history[-10:]:
        role = (msg.get("role") or "").strip().lower()
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            history_lines.append(f"User: {content}")
        elif role == "assistant":
            history_lines.append(f"Assistant: {content}")
        else:
            history_lines.append(f"{role.title() or 'Message'}: {content}")

    chat_history_block = "\n".join(history_lines).strip() or "No prior chat context."

    refinement_query = _build_refinement_query(query, trimmed_history)
    query_for_llm = refinement_query or query

    # If the user only wants a shorter rewrite, skip retrieval for speed.
    if refinement_query:
        context = ""
    else:
        # Retrieve top relevant chunks; include stage in search for better grounding.
        search_query = f"{stage_prediction}. {query}".strip() if stage_prediction else query
        docs = db.similarity_search(search_query, k=3)
        context = "\n\n".join([doc.page_content for doc in docs])

    # Keep prompt size manageable.
    context = context[:12000]
    stage_explanation_text = (stage_explanation_text or "")[:4000]
    stage_prediction = (stage_prediction or "").strip()
    stage_scope_instruction = _build_stage_scope_instruction(query, stage_prediction)

    wound_metrics_line = ""
    if (
        wound_area_percent is not None
        and wound_area_pixels is not None
        and wound_area_total_pixels is not None
        and (analysis_frame_height or 0) > 0
        and (analysis_frame_width or 0) > 0
    ):
        wound_metrics_line = (
            f"\nWOUND REGION ESTIMATE (same analysis image): ~{float(wound_area_percent):.1f}% of frame "
            f"({int(wound_area_pixels):,} / {int(wound_area_total_pixels):,} px, "
            f"{int(analysis_frame_width)}×{int(analysis_frame_height)}). "
            "Grad-CAM saliency, not clinical segmentation.\n"
        )

    stage_block = f"Predicted ulcer stage: {stage_prediction or 'Unknown'}\nConfidence: {confidence:.1f}%{wound_metrics_line}"
    heatmap_description = (
        "The provided image is a Grad-CAM heatmap overlay from the uploaded ulcer photo. "
        "It highlights the region the model focused on; treat it as the suspected ulcer zone."
    )

    # Image URL must be a data URL for local/base64 workflows.
    image_url: Optional[str] = None
    if heatmap_overlay_base64:
        image_url = f"data:image/png;base64,{heatmap_overlay_base64}"

    stage_explanation_text_clean = (stage_explanation_text or "").strip()
    stage_explanation_block = (
        f"Stage explanation (medical definitions + care guidance):\n{stage_explanation_text_clean}\n\n"
        if stage_explanation_text_clean
        else "Stage explanation: use the retrieved PDF context to define and explain the stage.\n\n"
    )

    general_pu_note = ""
    if _is_general_pressure_ulcer_bedsore_query(query):
        general_pu_note = (
            "\nIMPORTANT: The user asked a general question about pressure ulcers or bedsores. "
            "Answer generally (definition, synonyms, causes). Do not describe the answer as if it were only "
            "about the predicted stage below. Predicted stage is context for one line at the end only.\n"
        )

    user_text = f"""You are a medical AI assistant specializing in pressure ulcers.
{heatmap_description}

STAGE INFORMATION (from the earlier analysis):
{stage_block}
{general_pu_note}{stage_explanation_block}MEDICAL KNOWLEDGE CONTEXT (from the retrieved PDF chunks):
{context or 'No relevant PDF context retrieved.'}

CHAT HISTORY:
{chat_history_block}

USER QUESTION:
{query_for_llm}

Answer with medically accurate, practical guidance for the user's question.
If the retrieved context is insufficient, say so.
Always include a brief safety note: AI assistance, not a diagnosis.
{stage_scope_instruction or ""}
"""

    llm = _get_ollama_llm(temperature=0.3)

    system = SystemMessage(
        content=(
            "You are careful, clinically grounded, and concise. "
            "Use the given context and the image heatmap explanation. "
            "Do not invent facts not supported by the context. "
            "If there is a stage mismatch instruction, refuse instead of answering."
        )
    )

    # If the image failed to generate, gracefully fall back to text-only.
    if not image_url:
        messages = [system, HumanMessage(content=user_text)]
    else:
        messages = [
            system,
            HumanMessage(
                content=[
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": user_text},
                ]
            ),
        ]

    try:
        response = llm.invoke(messages)
        response_text = getattr(response, "content", str(response))
    except Exception:
        return _llm_unavailable_response()
    if refinement_query:
        return _format_refinement_output(response_text)
    return response_text

def ask_medical_question_text_chat(
    query: str,
    db: Any,
    *,
    stage_prediction: str = "",
    confidence: float = 0.0,
    diagnosis_report_text: str = "",
    chat_history: Optional[List[Dict[str, str]]] = None,
    wound_area_percent: Optional[float] = None,
    wound_area_pixels: Optional[int] = None,
    wound_area_total_pixels: Optional[int] = None,
    wound_area_cm2: Optional[float] = None,
    analysis_frame_height: Optional[int] = None,
    analysis_frame_width: Optional[int] = None,
    heatmap_available: bool = False,
):
    """
    Text-only medical RAG chat.

    This is meant for text-only Ollama models (e.g., `llama3.2:1b`), where we cannot
    reliably send the heatmap image to the LLM.

    Inputs:
    - stage_prediction + confidence: from the classifier
    - diagnosis_report_text: initial stage report (from RAG)
    - chat_history: previous messages to keep conversation continuity
    """
    if db is None:
        raise ValueError("Vector database (Chroma) is not initialized.")

    if _is_assistant_identity_question(query):
        return _assistant_identity_response()

    if _is_doctor_recommendation_query(query):
        return _doctor_recommendation_response(stage_prediction)

    if _is_why_prediction_explanation_question(query):
        if _is_stage_pair_comparison_query(query):
            return _stage_specific_comparison_easy_response(query, stage_prediction, confidence)
        return _explain_why_stage_was_predicted(
            stage_prediction,
            confidence,
            has_gradcam=heatmap_available,
        )

    if _is_color_question(query):
        return _stage_color_description(stage_prediction)

    global_stage_answer = _get_global_stage_answer(query, stage_prediction)
    if global_stage_answer:
        return global_stage_answer

    canonical_pu = _get_canonical_pu_bedsore_definition_answer(query, stage_prediction)
    if canonical_pu:
        return canonical_pu

    if _is_wound_area_question(query):
        if (
            wound_area_percent is not None
            and wound_area_pixels is not None
            and wound_area_total_pixels is not None
            and (analysis_frame_height or 0) > 0
            and (analysis_frame_width or 0) > 0
        ):
            return _format_wound_area_response(
                float(wound_area_percent),
                int(wound_area_pixels),
                int(wound_area_total_pixels),
                int(analysis_frame_height or 224),
                int(analysis_frame_width or 224),
                wound_area_cm2=wound_area_cm2,
            )
        return _wound_area_unavailable_response()

    chat_history = chat_history or []
    if not _topic_allowed_with_history(query, chat_history):
        return _topic_refusal_response()

    stage_mismatch = _enforce_stage_scope_or_refuse(query, stage_prediction)
    if stage_mismatch:
        return stage_mismatch

    # Avoid duplicating the user's latest message in the "CHAT HISTORY" section.
    trimmed_history = list(chat_history)
    if trimmed_history and trimmed_history[-1].get("role") == "user" and trimmed_history[-1].get("content") == query:
        trimmed_history = trimmed_history[:-1]

    history_lines: List[str] = []
    for msg in trimmed_history[-10:]:
        role = (msg.get("role") or "").strip().lower()
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            history_lines.append(f"User: {content}")
        elif role == "assistant":
            history_lines.append(f"Assistant: {content}")
        else:
            history_lines.append(f"{role.title() or 'Message'}: {content}")

    chat_history_block = "\n".join(history_lines).strip() or "No prior chat context."

    refinement_query = _build_refinement_query(query, trimmed_history)
    query_for_llm = refinement_query or query

    stage_prediction = (stage_prediction or "").strip()
    stage_scope_instruction = _build_stage_scope_instruction(query, stage_prediction)
    diagnosis_report_text = (diagnosis_report_text or "").strip()

    wound_metrics_block = ""
    if (
        wound_area_percent is not None
        and wound_area_pixels is not None
        and wound_area_total_pixels is not None
        and (analysis_frame_height or 0) > 0
        and (analysis_frame_width or 0) > 0
    ):
        wound_metrics_block = (
            f"WOUND REGION (analysis image {int(analysis_frame_width)}×{int(analysis_frame_height)} px): "
            f"~{float(wound_area_percent):.1f}% of frame = {int(wound_area_pixels):,} / "
            f"{int(wound_area_total_pixels):,} px (Grad-CAM saliency, not clinical tracing).\n"
        )

    # If the user only wants a shorter rewrite, skip retrieval for speed.
    if refinement_query:
        context = ""
    else:
        # Retrieve relevant PDF chunks; include stage for better grounding.
        search_query = f"{stage_prediction}. {query}".strip() if stage_prediction else query
        docs = db.similarity_search(search_query, k=3)
        context = "\n\n".join([doc.page_content for doc in docs])
    context = context[:6000]

    stage_block = f"{stage_prediction or 'Unknown'}, confidence {confidence:.1f}%"

    is_color_q = _is_color_question(query)

    if _is_general_pressure_ulcer_bedsore_query(query):
        stage_restriction_rule = (
            "- Follow STAGE SCOPE RULE below for general vs predicted-stage framing; "
            "do not answer as if the whole topic were only the predicted stage."
        )
    else:
        stage_restriction_rule = (
            "- Restrict the answer to the predicted stage only. "
            "If the question mentions a different stage, refuse briefly."
        )

    if is_color_q:
        prompt = f"""You are a wound-care specialist. Respond like a clinician: direct, precise, no filler.

Rules:
- Answer only what was asked about **wound color/appearance**. Do not discuss risks, treatments, or other topics.
- Use 1-2 short sentences, no bullet points, no headings.
- No preamble ("Great question", "Sure", etc.). Start directly with the color description.
- If the context lacks enough information, say: "The wound bed color for this stage is typically ..." using general knowledge.

STAGE: {stage_block}
STAGE SCOPE RULE: {stage_scope_instruction or 'No strict stage scope provided.'}
{wound_metrics_block}KNOWLEDGE BASE: {context or 'None.'}
CHAT HISTORY: {chat_history_block}
QUESTION: {query_for_llm}"""
    else:
        prompt = f"""You are a wound-care specialist. Respond like a clinician: direct, precise, no filler.

Rules:
- Answer only what was asked. Do not restate the question or repeat prior answers.
- Use bullet points for lists; plain sentences for explanations. Max 4-6 sentences or bullets.
- No preamble ("Great question", "Sure", "Certainly", "As a medical AI..."). Start with the answer.
- One safety reminder maximum, only if clinically relevant, at the end in one short sentence.
- If the context lacks enough information, say so in one sentence.
{stage_restriction_rule}

STAGE: {stage_block}
STAGE SCOPE RULE: {stage_scope_instruction or 'No strict stage scope provided.'}
{wound_metrics_block}DIAGNOSIS SUMMARY: {diagnosis_report_text[:800] if diagnosis_report_text else 'Not available.'}
KNOWLEDGE BASE: {context or 'None.'}
CHAT HISTORY: {chat_history_block}
QUESTION: {query_for_llm}"""

    llm = _get_ollama_llm(temperature=0.2)

    try:
        response = llm.invoke(prompt)
        response_text = getattr(response, "content", str(response))
    except Exception:
        return _llm_unavailable_response()
    if refinement_query:
        return _format_refinement_output(response_text)
    return response_text

def get_medical_rag_chain():
    """Initialize and return the vector DB (the chain is now just a function call)."""
    db = initialize_vector_db()
    return db
