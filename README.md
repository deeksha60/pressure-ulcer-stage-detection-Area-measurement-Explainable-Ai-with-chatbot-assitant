# PressureGuard AI

> AI-powered pressure ulcer staging, explainability, and clinical Q&A — fully local, no cloud API required.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet50-ee4c2c?logo=pytorch)
![React](https://img.shields.io/badge/React-18-61dafb?logo=react)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?logo=fastapi)
![Ollama](https://img.shields.io/badge/Ollama-llama3.2:1b-black)

---

## What This Does

- **Classifies** a pressure ulcer photograph into Stage 1–4 using a fine-tuned ResNet50 model
- **Visualises** the model's attention with a Grad-CAM heatmap overlay
- **Generates** a structured clinical summary and answers follow-up questions via a local RAG chatbot (no internet required)

For a full technical deep-dive, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Prerequisites

Install the following before proceeding:

| Requirement | Version | Notes |
|---|---|---|
| [Python](https://www.python.org/downloads/) | 3.10+ | Ensure added to PATH |
| [Node.js](https://nodejs.org/) | 18+ | Includes npm |
| [Ollama](https://ollama.com/download) | Latest | Local LLM runtime |
| Git | Any | For cloning the repo |
| CUDA GPU | Optional | 5–10× faster training; CPU works too |

---

## Quick Start

```powershell
# Windows
git clone https://github.com/deeksha60/pressure-ulcer-stage-detection-Area-measurement-Explainable-Ai-with-chatbot-assitant.git PressureUlcerDetection
cd PressureUlcerDetection
.\dev.ps1 install
.\dev.ps1 dev
```

```bash
# Linux / macOS
git clone https://github.com/deeksha60/pressure-ulcer-stage-detection-Area-measurement-Explainable-Ai-with-chatbot-assitant.git PressureUlcerDetection
cd PressureUlcerDetection
make install
make dev
```

Then open **http://localhost:5173** in your browser.

---

## Detailed Installation

### 1. Install Python Dependencies

```ba
pip install -r requirements.txt
```

This installs: PyTorch, torchvision, FastAPI, LangChain, ChromaDB, Ollama bindings, OpenCV, Pillow, sentence-transformers, and more. See `requirements.txt` for the full list.

> **GPU users:** If you have an NVIDIA GPU, install the CUDA-enabled PyTorch build first:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

### 2. Install Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

### 3. Pull the Ollama Model

Make sure Ollama is running, then pull the model:

```bash
ollama pull llama3.2:1b
```

This downloads ~700 MB. Verify it worked:

```bash
ollama list
# Should show: llama3.2:1b
```

> **If Ollama is not running:** Start it with `ollama serve` in a separate terminal (Linux/Mac), or launch the Ollama desktop app (Windows).

---

## Adding Training Data

### Folder Structure

Organise your images into the following directory layout. Folder names must match exactly.

```
data/raw/
├── train/
│   ├── stage_1/        ← Stage 1 pressure ulcer images
│   ├── stage_2/        ← Stage 2 pressure ulcer images
│   ├── stage_3/        ← Stage 3 pressure ulcer images
│   └── stage_4/        ← Stage 4 pressure ulcer images
├── valid/
│   ├── stage_1/
│   ├── stage_2/
│   ├── stage_3/
│   └── stage_4/
└── test/               ← Optional but recommended
    ├── stage_1/
    ├── stage_2/
    ├── stage_3/
    └── stage_4/
```

### What Each Stage Means

| Folder | Clinical Stage | Description |
|---|---|---|
| `stage_1` | Stage I | Non-blanchable redness, intact skin |
| `stage_2` | Stage II | Partial thickness skin loss, shallow open wound |
| `stage_3` | Stage III | Full thickness skin loss, visible subcutaneous tissue |
| `stage_4` | Stage IV | Full thickness tissue loss, exposed bone/tendon/muscle |

### Image Requirements

| Property | Requirement |
|---|---|
| Format | JPG, JPEG, or PNG |
| Minimum size | Any (resized to 224×224 during training) |
| Minimum images per class | ~50 (200+ recommended for good accuracy) |
| Recommended split | 70% train / 20% valid / 10% test |

### Recommended Split Ratio

```
Total images per stage: 200 examples
├── train/stage_X/   →  140 images  (70%)
├── valid/stage_X/   →   40 images  (20%)
└── test/stage_X/    →   20 images  (10%)
```

### Using a Roboflow or Existing Dataset

If your dataset comes pre-organised with a different structure (e.g., all images in one folder with a CSV), use the included utility to restructure it:

```bash
python restructure_dataset.py
```

Edit `restructure_dataset.py` to point at your source folder and CSV before running.

---

## Training the Model

### Run Training

```bash
python src/model/train.py
```

### What You Will See

```
Using device: cpu   (or: cuda)
Found classes: ['stage_1', 'stage_2', 'stage_3', 'stage_4']
Epoch 1/10 — Train Loss: 1.2341 | Val Loss: 0.9823 | Val Acc: 62.50%  ← Model saved
Epoch 2/10 — Train Loss: 0.8912 | Val Loss: 0.7654 | Val Acc: 71.25%  ← Model saved
...
Epoch 10/10 — Train Loss: 0.3421 | Val Loss: 0.4123 | Val Acc: 85.00%
Training complete. Best model saved to models/ulcer_resnet_best.pth
```

- `Train Loss` decreasing = model is learning
- `Val Acc` increasing = it's generalising, not just memorising
- `← Model saved` = validation loss improved; best weights updated

### Where Weights Are Saved

| File | When saved | Use |
|---|---|---|
| `models/ulcer_resnet_best.pth` | Every time val loss improves | Used by the app (best generalisation) |
| `models/ulcer_resnet_final.pth` | After the last epoch | Final state regardless of best |
| `models/class_names.json` | Once, at start of training | Maps integer index → stage name |

### Adjusting Hyperparameters

Open `src/model/train.py` and edit the `train_model()` call at the bottom:

```python
train_model(
    data_dir="data/raw",
    num_epochs=10,      # increase for more training (e.g., 20)
    batch_size=32,      # reduce to 16 if you run out of memory
    lr=0.001            # lower to 0.0001 for finer fine-tuning
)
```

### Training Time Estimates

| Hardware | ~Time per epoch (200 images/class) |
|---|---|
| NVIDIA GPU (RTX 3060+) | ~30 seconds |
| Apple M1/M2 | ~2 minutes |
| CPU (modern laptop) | ~8–15 minutes |

---

## Pre-Run Checklist

Before starting the application, verify all of the following:

- [ ] **Model weights exist:**
  ```bash
  ls models/ulcer_resnet_best.pth
  ```

- [ ] **Class names file exists** (auto-created by training):
  ```bash
  ls models/class_names.json
  # contents should be: ["stage_1", "stage_2", "stage_3", "stage_4"]
  ```

- [ ] **Knowledge base PDF exists:**
  ```bash
  ls "data/knowledge_base/Pressure ulcer - Wikipedia.pdf"
  ```

- [ ] **Ollama is running and model is available:**
  ```bash
  ollama list
  # Must show: llama3.2:1b
  ```

- [ ] **Frontend node_modules installed:**
  ```bash
  ls frontend/node_modules
  ```

---

## Running the Application

### Windows

```powershell
.\dev.ps1 dev
```

### Linux / macOS

```bash
make dev
```

Both commands start the backend on port 8000 and the frontend on port 5173 simultaneously.

### Manual Start (if scripts fail)

Open two separate terminals:

**Terminal 1 — Backend:**
```bash
python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 2 — Frontend:**
```bash
cd frontend
npm run dev
```

### Access the Application

| URL | What it is |
|---|---|
| http://localhost:5173 | Main web UI |
| http://localhost:8000/docs | Interactive API documentation (Swagger UI) |
| http://localhost:8000/redoc | API reference (ReDoc) |

---

## Environment Variables

All settings have sensible defaults and work out of the box. Override them by setting environment variables before starting the backend.

| Variable | Default | Description |
|---|---|---|
| `CLASSIFIER_MODEL_PATH` | `models/ulcer_resnet_best.pth` | Path to trained model weights |
| `OLLAMA_MODEL` | `llama3.2:1b` | Ollama model name to use |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server address |
| `FRONTEND_ORIGIN` | `http://localhost:5173` | CORS allowed origin for the frontend |

**Example — use a different model:**
```powershell
# Windows PowerShell
$env:OLLAMA_MODEL = "llama3.2:3b"
python -m uvicorn backend.main:app --reload --port 8000
```

```bash
# Linux / macOS
OLLAMA_MODEL=llama3.2:3b python -m uvicorn backend.main:app --reload --port 8000
```

---

## Project Structure

```
PressureUlcerDetection/
│
├── backend/
│   ├── __init__.py
│   └── main.py                  # FastAPI app — /api/predict and /api/chat endpoints
│
├── src/
│   ├── model/
│   │   └── train.py             # ResNet50 training pipeline
│   ├── data/
│   │   └── dataset.py           # DataLoader creation and augmentation transforms
│   ├── explainability/
│   │   └── grad_cam.py          # Grad-CAM heatmap generation
│   └── chatbot/
│       └── rag.py               # RAG pipeline (ChromaDB + Ollama)
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx              # Main React component (all UI logic)
│   │   ├── styles.css           # All styles (no CSS framework)
│   │   └── main.jsx             # React DOM entry point
│   ├── index.html
│   └── package.json
│
├── data/
│   └── raw/
│       ├── train/               # Training images (stage_1–4 folders)
│       ├── valid/               # Validation images
│       ├── test/                # Test images
│       └── knowledge_base/
│           ├── Pressure ulcer - Wikipedia.pdf   # RAG knowledge source
│           └── chroma_db/       # ChromaDB vector store (auto-created)
│
├── models/
│   ├── ulcer_resnet_best.pth    # Best trained model weights (~94 MB)
│   ├── ulcer_resnet_final.pth   # Final epoch weights
│   └── class_names.json         # ["stage_1", "stage_2", "stage_3", "stage_4"]
│
├── docs/
│   └── ARCHITECTURE.md          # Full technical architecture documentation
│
├── app.py                       # Legacy Streamlit UI (standalone, no FastAPI)
├── restructure_dataset.py       # Utility to reorganise raw dataset folders
├── requirements.txt             # Python dependencies
├── Makefile                     # Linux/macOS task runner
└── dev.ps1                      # Windows PowerShell task runner
```

---

## Troubleshooting

### `make` is not recognized (Windows)

`make` is a Unix tool. Use the PowerShell alternative:
```powershell
.\dev.ps1 install   # instead of: make install
.\dev.ps1 dev       # instead of: make dev
```

Or install make via winget: `winget install GnuWin32.Make`

---

### `uvicorn` not found

The `uvicorn` executable may not be on PATH. Use the module form:
```bash
python -m uvicorn backend.main:app --reload --port 8000
```

---

### Ollama connection refused

The Ollama server is not running. Start it:
```bash
ollama serve          # Linux / macOS
```
On Windows, launch the Ollama desktop application from the Start menu.

---

### Model weights not found at startup

```
RuntimeError: Classifier weights not found: models/ulcer_resnet_best.pth
```

You need to train the model first:
```bash
python src/model/train.py
```

---

### CUDA out of memory during training

Reduce the batch size in `src/model/train.py`:
```python
train_model(data_dir="data/raw", batch_size=16)   # or 8
```

---

### ChromaDB error on startup

```
ValueError: Collection already exists with different metadata
```

The vector store is stale. Delete it and let it rebuild:
```bash
rm -rf "data/knowledge_base/chroma_db"
```

---

### Frontend shows blank page or CORS error

Ensure the backend is running on port 8000 before opening the frontend. Check the browser console — a CORS error means the backend is not reachable. Verify with:
```bash
curl http://localhost:8000/docs
```

---

## Not for Clinical Use

This project is for **educational and research purposes only**. It must not be used as a substitute for professional medical diagnosis, treatment, or advice. Always consult a qualified healthcare professional for pressure ulcer assessment and management.
