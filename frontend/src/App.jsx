import React, { useEffect, useRef, useState } from "react";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

/* ─── Inline SVG helpers ─────────────────────────────────────────────────── */
function IconCross({ className }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <rect x="9" y="2" width="6" height="20" rx="2.5" fill="currentColor" />
      <rect x="2" y="9" width="20" height="6" rx="2.5" fill="currentColor" />
    </svg>
  );
}

function IconUpload({ className }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
      <path strokeLinecap="round" strokeLinejoin="round" d="M12 16V8m0 0-3 3m3-3 3 3" />
      <path strokeLinecap="round" strokeLinejoin="round" d="M20.25 16.5v1.875A2.625 2.625 0 0 1 17.625 21H6.375A2.625 2.625 0 0 1 3.75 18.375V16.5" />
      <path strokeLinecap="round" strokeLinejoin="round" d="M3.75 8.25h16.5" />
    </svg>
  );
}

function IconCheck() {
  return (
    <svg viewBox="0 0 14 14" fill="none" width="12" height="12" aria-hidden="true">
      <path d="M2 7l4 4 6-6" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function IconDocument({ className }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
      <path strokeLinecap="round" strokeLinejoin="round" d="M9 12h6m-6 4h6M5.25 7.5h13.5M5.25 4.5A2.25 2.25 0 0 0 3 6.75v10.5A2.25 2.25 0 0 0 5.25 19.5h13.5A2.25 2.25 0 0 0 21 17.25V6.75A2.25 2.25 0 0 0 18.75 4.5H5.25z" />
    </svg>
  );
}

function IconSend() {
  return (
    <svg viewBox="0 0 20 20" fill="currentColor" width="17" height="17" aria-hidden="true">
      <path d="M3.105 3.105a.75.75 0 0 1 .814-.156l13.5 6a.75.75 0 0 1 0 1.302l-13.5 6a.75.75 0 0 1-1.05-.916L4.613 10 2.869 4.665a.75.75 0 0 1 .236-.56z" />
    </svg>
  );
}

function IconChat() {
  return (
    <svg viewBox="0 0 20 20" fill="currentColor" width="16" height="16" aria-hidden="true">
      <path fillRule="evenodd" d="M2 5a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2H6l-4 4V5z" clipRule="evenodd" />
    </svg>
  );
}

/* ─── Stage Badge ─────────────────────────────────────────────────────────── */
const SEVERITY_LABELS = { 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Critical" };

function StageBadge({ stage }) {
  const num = parseInt(stage?.match(/\d+/)?.[0] || "0", 10);
  const cls = num >= 1 && num <= 4 ? `stageBadge stage${num}` : "stageBadge";
  const pretty = stage ? stage.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase()) : "Unknown";
  return (
    <div className={cls}>
      <span className="stageBadgeLabel">Predicted Stage</span>
      <span className="stageBadgeNum">{pretty}</span>
      {num >= 1 && num <= 4 && (
        <span className="stageBadgeSev">{SEVERITY_LABELS[num]}</span>
      )}
    </div>
  );
}

/* ─── Markdown renderer (no external library) ────────────────────────────── */

// Renders **bold** and *italic* within a single line of text
function inlineFormat(text, keyPrefix = "") {
  const result = [];
  const re = /(\*\*(.+?)\*\*|\*(.+?)\*)/g;
  let last = 0;
  let k = 0;
  let m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) result.push(text.slice(last, m.index));
    if (m[0].startsWith("**")) {
      result.push(<strong key={keyPrefix + k++}>{m[2]}</strong>);
    } else {
      result.push(<em key={keyPrefix + k++}>{m[3]}</em>);
    }
    last = m.index + m[0].length;
  }
  if (last < text.length) result.push(text.slice(last));
  return result.length === 0 ? text : result;
}

// Full block-level markdown → React elements
function renderMarkdown(text, prefix = "md") {
  if (!text) return null;
  const lines = text.split("\n");
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const raw = lines[i];
    const trimmed = raw.trim();

    // Headings: # ## ###
    if (/^#{1,3}\s/.test(trimmed)) {
      const level = trimmed.match(/^(#{1,3})\s/)[1].length;
      const content = trimmed.replace(/^#{1,3}\s+/, "").replace(/\*\*/g, "");
      const cls = ["mdH1", "mdH2", "mdH3"][level - 1];
      blocks.push(<div key={`${prefix}-${i}`} className={cls}>{content}</div>);
      i++;
      continue;
    }

    // Bullet list: lines starting with - * •
    if (/^[-*•]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        const itemText = lines[i].trim().replace(/^[-*•]\s+/, "");
        items.push(<li key={i}>{inlineFormat(itemText, `li-${i}-`)}</li>);
        i++;
      }
      blocks.push(<ul key={`${prefix}-ul-${i}`} className="mdList">{items}</ul>);
      continue;
    }

    // Numbered list: 1. 2. etc.
    if (/^\d+\.\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        const itemText = lines[i].trim().replace(/^\d+\.\s+/, "");
        items.push(<li key={i}>{inlineFormat(itemText, `li-${i}-`)}</li>);
        i++;
      }
      blocks.push(<ol key={`${prefix}-ol-${i}`} className="mdList mdListOrdered">{items}</ol>);
      continue;
    }

    // Empty line
    if (!trimmed) {
      blocks.push(<div key={`${prefix}-sp-${i}`} className="mdSpacer" />);
      i++;
      continue;
    }

    // Plain paragraph
    blocks.push(<p key={`${prefix}-p-${i}`} className="mdPara">{inlineFormat(trimmed, `p-${i}-`)}</p>);
    i++;
  }

  return blocks;
}

/* ─── Chat Bubble ────────────────────────────────────────────────────────── */
function ChatBubble({ role, content }) {
  const isUser = role === "user";
  return (
    <div className={`chatBubble ${isUser ? "user" : "assistant"}`}>
      {!isUser && (
        <div className="aiBubbleAvatar" aria-hidden="true">
          <IconCross className="aiAvatarIcon" />
        </div>
      )}
      <div className="chatBubbleBody">
        {isUser
          ? <div className="chatBubbleContent">{content}</div>
          : <div className="chatBubbleContent mdContent">{renderMarkdown(content, `chat-${role}`)}</div>
        }
      </div>
    </div>
  );
}

/* ─── Loading Steps ──────────────────────────────────────────────────────── */
const LOAD_STEPS = [
  "Running model inference\u2026",
  "Generating Grad-CAM heatmap\u2026",
  "Building diagnosis report\u2026",
];

function LoadingSteps({ step }) {
  return (
    <div className="loadingSteps">
      {LOAD_STEPS.map((label, i) => {
        const state = i + 1 < step ? "done" : i + 1 === step ? "active" : "pending";
        return (
          <div key={i} className={`loadStep ${state}`}>
            <div className="loadStepDot">
              {state === "done"   ? <IconCheck /> :
               state === "active" ? <div className="spinnerInline" /> :
               <span>{i + 1}</span>}
            </div>
            <span className="loadStepLabel">{label}</span>
          </div>
        );
      })}
    </div>
  );
}

/* ─── Step Bar ───────────────────────────────────────────────────────────── */
const STEPS = ["Upload", "Analyzing", "Results", "Chat"];

function StepBar({ current }) {
  return (
    <div className="stepBar">
      <div className="stepBarInner">
        {STEPS.map((label, i) => (
          <React.Fragment key={i}>
            <div className={`stepItem${i === current ? " active" : ""}${i < current ? " done" : ""}`}>
              <div className="stepDot">
                {i < current ? <IconCheck /> : <span>{i + 1}</span>}
              </div>
              <span className="stepLabel">{label}</span>
            </div>
            {i < STEPS.length - 1 && (
              <div className={`stepLine${i < current ? " done" : ""}`} />
            )}
          </React.Fragment>
        ))}
      </div>
    </div>
  );
}

/* ─── Main App ───────────────────────────────────────────────────────────── */
export default function App() {
  const [file, setFile]               = useState(null);
  const [previewUrl, setPreviewUrl]   = useState("");
  const [dragOver, setDragOver]       = useState(false);

  const [detecting, setDetecting]         = useState(false);
  const [detectionDone, setDetectionDone] = useState(false);
  const [loadStep, setLoadStep]           = useState(0);

  const [stagePrediction, setStagePrediction] = useState("");
  const [confidence, setConfidence]           = useState(0);
  const [heatmapB64, setHeatmapB64]           = useState("");
  const [diagnosisReport, setDiagnosisReport] = useState("");
  const [woundAreaPercent, setWoundAreaPercent] = useState(null);
  const [woundAreaPixels, setWoundAreaPixels] = useState(null);
  const [woundAreaTotalPixels, setWoundAreaTotalPixels] = useState(null);
  const [woundAreaCm2, setWoundAreaCm2] = useState(null);
  const [analysisFrameW, setAnalysisFrameW] = useState(null);
  const [analysisFrameH, setAnalysisFrameH] = useState(null);
  const [error, setError]                     = useState("");

  const [chatOpen, setChatOpen]         = useState(false);
  const [chatMessages, setChatMessages] = useState([]);
  const [chatInput, setChatInput]       = useState("");
  const [chatSending, setChatSending]   = useState(false);

  const chatEndRef = useRef(null);

  const canDetect = !!file && !detecting;
  const canChat   = detectionDone && stagePrediction && !detecting;

  const currentStep = detecting ? 1 : detectionDone ? (chatOpen ? 3 : 2) : 0;

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [chatMessages]);

  function applyFile(f) {
    if (!f) return;
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
    setDetectionDone(false);
    setChatOpen(false);
    setChatMessages([]);
    setError("");
    setWoundAreaPercent(null);
    setWoundAreaPixels(null);
    setWoundAreaTotalPixels(null);
    setWoundAreaCm2(null);
    setAnalysisFrameW(null);
    setAnalysisFrameH(null);
  }

  function onFileChange(e) {
    applyFile(e.target.files?.[0] || null);
  }

  async function onDetect() {
    if (!file) return;
    setError("");
    setDetecting(true);
    setDetectionDone(false);
    setChatOpen(false);
    setChatMessages([]);
    setLoadStep(1);

    const t1 = setTimeout(() => setLoadStep(2), 1800);
    const t2 = setTimeout(() => setLoadStep(3), 3400);

    const form = new FormData();
    form.append("file", file);

    try {
      const res = await fetch(API_BASE_URL + "/api/predict", {
        method: "POST",
        body: form,
      });
      if (!res.ok) {
        const msg = await res.text();
        throw new Error(msg || "Predict request failed");
      }
      const data = await res.json();
      setStagePrediction(data.stage_prediction || "");
      setConfidence(typeof data.confidence === "number" ? data.confidence : 0);
      setHeatmapB64(data.heatmap_overlay_png_base64 || "");
      setDiagnosisReport(data.diagnosis_report_text || "");
      setWoundAreaPercent(
        typeof data.wound_area_percent === "number" ? data.wound_area_percent : null
      );
      setWoundAreaPixels(
        typeof data.wound_area_pixels === "number" ? data.wound_area_pixels : null
      );
      setWoundAreaTotalPixels(
        typeof data.wound_area_total_pixels === "number" ? data.wound_area_total_pixels : null
      );
      setWoundAreaCm2(
        typeof data.wound_area_cm2 === "number" ? data.wound_area_cm2 : null
      );
      setAnalysisFrameW(
        typeof data.analysis_frame_width === "number" ? data.analysis_frame_width : null
      );
      setAnalysisFrameH(
        typeof data.analysis_frame_height === "number" ? data.analysis_frame_height : null
      );
      setDetectionDone(true);
    } catch (e) {
      setError("Detection failed: " + (e?.message || String(e)));
    } finally {
      clearTimeout(t1);
      clearTimeout(t2);
      setLoadStep(0);
      setDetecting(false);
    }
  }

  async function onSendChat() {
    if (!chatInput.trim() || chatSending) return;
    setError("");
    setChatSending(true);
    const userMsg = chatInput.trim();
    setChatInput("");
    const nextMessages = [...chatMessages, { role: "user", content: userMsg }];
    setChatMessages(nextMessages);

    try {
      const res = await fetch(API_BASE_URL + "/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: userMsg,
          stage_prediction: stagePrediction,
          confidence,
          diagnosis_report_text: diagnosisReport,
          chat_history: nextMessages,
          wound_area_percent: woundAreaPercent,
          wound_area_pixels: woundAreaPixels,
          wound_area_total_pixels: woundAreaTotalPixels,
          wound_area_cm2: woundAreaCm2,
          analysis_frame_width: analysisFrameW,
          analysis_frame_height: analysisFrameH,
          heatmap_available: Boolean(heatmapB64 && heatmapB64.length > 0),
        }),
      });
      if (!res.ok) {
        const msg = await res.text();
        throw new Error(msg || "Chat request failed");
      }
      const data = await res.json();
      setChatMessages([...nextMessages, { role: "assistant", content: data.answer_text || "" }]);
    } catch (e) {
      setChatMessages([
        ...nextMessages,
        {
          role: "assistant",
          content:
            "Sorry, I couldn\u2019t answer right now. Please ensure the backend is running and Ollama is available.\n\n" +
            (e?.message || String(e)),
        },
      ]);
    } finally {
      setChatSending(false);
    }
  }

  function openChat() {
    if (!canChat) return;
    setChatOpen(true);
    if (chatMessages.length === 0) {
      setChatMessages([{
        role: "assistant",
        content:
          "I\u2019ve analyzed the uploaded image and the predicted ulcer stage. Ask me follow-up questions about treatment, risk factors, and care guidance.",
      }]);
    }
  }

  return (
    <div className="page">
      {/* ── Header ── */}
      <header className="appHeader">
        <div className="headerInner">
          <div className="headerBrand">
            <IconCross className="headerIcon" />
            <div>
              <span className="headerTitle">PressureGuard AI</span>
              <span className="headerSubtitle">Pressure Ulcer Detection &amp; Clinical Assistant</span>
            </div>
          </div>
          <div className="headerBadge">AI-Powered</div>
        </div>
      </header>

      {/* ── Step Bar ── */}
      <StepBar current={currentStep} />

      <div className="workspaceLayout">
      <main className="workspaceMain">
        {/* ── Card 1: Upload ── */}
        <div className="card">
          <div className="cardTitle">
            <span className="cardTitleNum">1</span>
            Upload Image
          </div>

          <input
            id="fileInput"
            type="file"
            accept="image/*"
            onChange={onFileChange}
            disabled={detecting}
            style={{ display: "none" }}
          />

          <label
            htmlFor="fileInput"
            className={`dropZone${dragOver ? " dragOver" : ""}${file ? " hasFile" : ""}${detecting ? " disabled" : ""}`}
            onDragOver={(e) => { e.preventDefault(); if (!detecting) setDragOver(true); }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              if (!detecting) applyFile(e.dataTransfer.files?.[0]);
            }}
          >
            <IconUpload className="dropIcon" />
            <span className="dropTitle">
              {file ? file.name : "Drop image here or click to browse"}
            </span>
            <span className="dropHint">Supports JPG, PNG, WEBP</span>
          </label>

          {previewUrl && (
            <div className="previewWrap">
              <img className="previewImg" src={previewUrl} alt="Uploaded preview" />
            </div>
          )}

          <button className="detectBtn" onClick={onDetect} disabled={!canDetect}>
            {detecting ? (
              <>
                <div className="spinnerInline" />
                Analyzing&hellip;
              </>
            ) : (
              <>
                <IconCross className="aiAvatarIcon" />
                Detect Ulcer Stage
              </>
            )}
          </button>
        </div>

        {/* ── Card 2: Loading / Results ── */}
        {(detecting || detectionDone) && (
          <div className={`card${detecting ? " loadingCard" : ""}`}>
            <div className="cardTitle">
              <span className="cardTitleNum">2</span>
              {detecting ? "Analyzing\u2026" : "Results"}
            </div>

            {error && <div className="error">&#9888; {error}</div>}

            {detecting ? (
              <LoadingSteps step={loadStep} />
            ) : (
              <>
                <div className="imageGrid">
                  {previewUrl && (
                    <div className="imagePane">
                      <span className="imagePaneLabel">Original Image</span>
                      <img className="resultImg" src={previewUrl} alt="Original uploaded" />
                    </div>
                  )}
                  {heatmapB64 ? (
                    <div className="imagePane">
                      <span className="imagePaneLabel">Grad-CAM Heatmap</span>
                      <img
                        className="resultImg"
                        src={"data:image/png;base64," + heatmapB64}
                        alt="Grad-CAM heatmap overlay"
                      />
                    </div>
                  ) : (
                    <div className="imagePane">
                      <span className="imagePaneLabel">Grad-CAM Heatmap</span>
                      <div className="hint">Heatmap not available.</div>
                    </div>
                  )}
                </div>

                <div className="stageRow">
                  <StageBadge stage={stagePrediction} />
                  <div className="confidenceBlock">
                    <div className="confidenceLabel">
                      <span>Model Confidence</span>
                      <span className="confidenceValue">{confidence.toFixed(1)}%</span>
                    </div>
                    <div className="confidenceTrack">
                      <div className="confidenceFill" style={{ width: `${confidence}%` }} />
                    </div>
                  </div>
                </div>

                {woundAreaPercent != null &&
                  woundAreaPixels != null &&
                  woundAreaTotalPixels != null &&
                  analysisFrameW != null &&
                  analysisFrameH != null && (
                  <div className="hint" style={{ marginBottom: "0.75rem" }}>
                    Wound region estimate (analysis {analysisFrameW}×{analysisFrameH} px):{" "}
                    <strong>{woundAreaPercent.toFixed(1)}%</strong> of frame (
                    {woundAreaPixels.toLocaleString()} / {woundAreaTotalPixels.toLocaleString()} px,
                    Grad-CAM saliency — not clinical tracing).
                    {woundAreaCm2 != null && (
                      <>
                        <br />
                        Approx. area: <strong>{woundAreaCm2.toFixed(2)} cm²</strong>
                      </>
                    )}
                  </div>
                )}

                {diagnosisReport && (
                  <div className="reportCard">
                    <div className="reportCardHeader">
                      <IconDocument className="reportIcon" />
                      <span className="reportCardTitle">Clinical Diagnosis Report</span>
                    </div>
                    <div className="reportBody mdContent">
                      {renderMarkdown(diagnosisReport, "report")}
                    </div>
                  </div>
                )}

                <div className="divider" />

                <button className="chatMoreBtn" disabled={!canChat} onClick={openChat}>
                  <IconChat />
                  Chat with AI Assistant
                </button>
              </>
            )}
          </div>
        )}

      </main>

      {/* ── Chat Panel (30% split, slides in) ── */}
      <div className={`workspaceChatPane${chatOpen ? " open" : ""}`}>
        <div className="chatPanel">
          <div className="chatPanelHeader">
            <div>
              <div className="chatPanelTitle">
                <div className="chatOnlineIndicator" />
                AI Clinical Assistant
              </div>
              {stagePrediction && (
                <div className="chatPanelMeta">
                  {stagePrediction.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase())}
                  {" \u2014 "}{confidence.toFixed(1)}% confidence
                </div>
              )}
            </div>
            <button
              className="chatCloseBtn"
              onClick={() => setChatOpen(false)}
              aria-label="Close chat"
            >
              &#x2715;
            </button>
          </div>

          <div className="chatScroll">
            {chatMessages.map((m, idx) => (
              <ChatBubble key={idx} role={m.role} content={m.content} />
            ))}
            <div ref={chatEndRef} />
          </div>

          <div className="chatInputRow">
            <input
              className="chatTextInput"
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              placeholder="Ask about treatment, risk factors"
              onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) onSendChat(); }}
              disabled={chatSending}
            />
            <button
              className="chatSendBtn"
              onClick={onSendChat}
              disabled={chatSending || !chatInput.trim()}
              aria-label="Send message"
            >
              {chatSending ? <div className="spinnerInline" /> : <IconSend />}
            </button>
          </div>
        </div>
      </div>

      </div>{/* end workspaceLayout */}
    </div>
  );
}
