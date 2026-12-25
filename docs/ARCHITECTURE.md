# PressureGuard AI —  Deep Dive

> **Who this is for:** Students, researchers, or anyone who wants to understand *how* this system works under the hood — especially the machine learning and AI parts. No deep expertise required, but basic familiarity with Python and the idea of a neural network will help.

---

## Table of Contents

1. [What Does This System Do?](#1-what-does-this-system-do)
2. [The Dataset](#2-the-dataset)
3. [The ML Model — ResNet50 Transfer Learning](#3-the-ml-model--resnet50-transfer-learning) ★
4. [Grad-CAM — Making the AI Explain Itself](#4-grad-cam--making-the-ai-explain-itself) ★
5. [RAG — Giving the AI Medical Knowledge](#5-rag--giving-the-ai-medical-knowledge) ★
6. [How Everything Connects](#6-how-everything-connects)
7. [Limitations & Future Work](#7-limitations--future-work)

---

## 1. What Does This System Do?

Pressure ulcers (also called bedsores) are wounds that develop when skin is under prolonged pressure. Clinicians classify them into **four stages** based on severity — from a reddened patch (Stage 1) to deep tissue damage (Stage 4). Early, accurate staging guides treatment decisions.

This system does three things automatically:

1. **Classifies** a photo of a pressure ulcer into Stage 1, 2, 3, or 4 using a trained deep learning model.
2. **Highlights** which part of the image the model focused on (Grad-CAM heatmap), building clinician trust.
3. **Generates** a concise clinical summary and answers follow-up questions using a local AI chatbot grounded in medical knowledge (RAG).

### System Overview

```
  User uploads image
          │
          ▼
  FastAPI  /api/predict
          │
   ┌──────┴───────┬─────────────────┐
   ▼              ▼                 ▼
ResNet50      Grad-CAM          RAG Pipeline
Stage +       Heatmap           Diagnosis
confidence    overlay           report
   │              │                 │
   └──────┬───────┴─────────────────┘
          ▼
  React Frontend
  (stage + heatmap + report shown)
          │
          │  User clicks "Chat with AI"
          ▼
  FastAPI  /api/chat
          │
          ▼
  RAG + Ollama
          │
          ▼
  Answer returned to frontend
```

---

## 2. The Dataset

### 2.1 What the Data Looks Like

The model is trained on close-up photographs of pressure ulcers, labelled by clinical stage. Images vary in lighting, skin tone, wound size, and camera angle — reflecting real-world clinical photography.

### 2.2 Folder Structure

PyTorch expects data organised by class in separate folders. The exact layout required:

```
data/raw/
├── train/          ← 70% of your images (used to train weights)
│   ├── stage_1/    ← Stage 1 images only
│   ├── stage_2/
│   ├── stage_3/
│   └── stage_4/
├── valid/          ← 20% of images (used to tune & monitor)
│   ├── stage_1/
│   ├── stage_2/
│   ├── stage_3/
│   └── stage_4/
└── test/           ← 10% of images (final evaluation only)
    ├── stage_1/
    ├── stage_2/
    ├── stage_3/
    └── stage_4/
```

PyTorch's `ImageFolder` loader reads this structure automatically and assigns integer labels (0=stage_1, 1=stage_2, 2=stage_3, 3=stage_4).

### 2.3 Data Augmentation — Why We Artificially Vary the Images

Training on the same raw images repeatedly causes **overfitting** — the model memorises training photos rather than learning general features. Augmentation creates varied versions of each image on-the-fly during training.

```
  ┌─────────────────────────┐
  │   Raw Image (any size)  │
  └────────────┬────────────┘
               │
               ▼
  ┌─────────────────────────┐
  │  Resize to 224 × 224    │
  └────────────┬────────────┘
               │
               ▼
  ┌─────────────────────────┐
  │  Random Horizontal Flip │  p = 0.5
  └────────────┬────────────┘
               │
               ▼
  ┌─────────────────────────┐
  │  Random Vertical Flip   │  p = 0.5
  └────────────┬────────────┘
               │
               ▼
  ┌─────────────────────────┐
  │  Random Rotation        │  ± 15 degrees
  └────────────┬────────────┘
               │
               ▼
  ┌─────────────────────────┐
  │  Color Jitter           │  brightness ± 10%,  contrast ± 10%
  └────────────┬────────────┘
               │
               ▼
  ┌─────────────────────────┐
  │  Convert to Tensor      │
  └────────────┬────────────┘
               │
               ▼
  ┌─────────────────────────┐
  │  Normalize              │  mean = [0.485, 0.456, 0.406]
  │  (ImageNet stats)       │  std  = [0.229, 0.224, 0.225]
  └────────────┬────────────┘
               │
               ▼
  ┌─────────────────────────┐
  │  Model-ready Tensor     │  shape: 3 × 224 × 224
  └─────────────────────────┘
```

| Augmentation | Why it helps for ulcer images |
|---|---|
| Horizontal / Vertical flip | Ulcers appear on any body surface in any orientation |
| Rotation ±15° | Camera angle varies in clinical photography |
| Color jitter | Lighting, skin tone, and wound color differ between photos |
| Normalization | Aligns pixel values with what ResNet50 was pre-trained on |

Augmentation is applied **only during training**. Validation and test images are just resized and normalised — no artificial variation — so we get a fair measure of real-world performance.

### 2.4 ImageNet Normalization — Why We Use It for Medical Images

ResNet50 was trained on ImageNet, which used:

- Mean: `[0.485, 0.456, 0.406]` (R, G, B)
- Std: `[0.229, 0.224, 0.225]`

Even though pressure ulcer photos are not natural photos, we reuse these exact statistics. This is because the pre-trained convolutional layers expect inputs in this numerical range. Deviating from it would distort the feature representations those layers learned, harming transfer learning.

---

## 3. The ML Model — ResNet50 Transfer Learning

### 3.1 What is a Convolutional Neural Network (CNN)?

A CNN processes an image through a hierarchy of learnable filters. Each layer detects increasingly abstract patterns:

```
Layer 1  →  Detects edges, corners, colour gradients
Layer 2  →  Combines edges into textures and shapes
Layer 3  →  Recognises parts (e.g., necrotic tissue patches)
Layer 4  →  Understands full wound characteristics
FC Layer →  Makes final classification decision
```

Think of it like a pipeline of specialists: an edge detector passes its findings to a shape detector, which passes to a texture expert, which finally hands off to a classifier.

### 3.2 What is ResNet50?

**ResNet** stands for **Residual Network**. The "50" means it has 50 layers deep. The key innovation of ResNet is the **residual (skip) connection** — a shortcut that lets the gradient flow backwards more easily during training, solving the "vanishing gradient" problem that makes very deep networks hard to train.

```
Standard layer:          Residual block:

Input → [Conv] → Output  Input ──────────────────────┐
                               ↓                      ↓
                           [Conv1]                [Addition]
                               ↓                      ↑
                           [BN+ReLU]            [Conv2 output]
                               ↓
                           [Conv2] ──────────────────→ ↑
```

The shortcut means: even if the convolutional layers learn nothing useful, the output is at least as good as the input. This makes training very deep networks stable and fast.

ResNet50 has been pre-trained on **ImageNet** — 1.2 million photos across 1,000 categories. During that training it learned to detect all sorts of visual features that transfer well to medical imaging.

### 3.3 Transfer Learning — Don't Start from Scratch

Training a 50-layer CNN from random weights on a small medical dataset would take weeks and likely overfit. Instead, we use **transfer learning**:

```
  ┌──────────────────────────────────────────────┐
  │  ResNet50 pre-trained on ImageNet            │
  │  1.2 million images, 1000 categories         │
  │  Already knows: edges, textures, shapes      │
  └─────────────────────┬────────────────────────┘
                        │
                        │  Transfer Learning
                        │
          ┌─────────────┴─────────────┐
          │                           │
          ▼                           ▼
  ┌───────────────────┐     ┌─────────────────────┐
  │  FREEZE           │     │  REPLACE & TRAIN    │
  │  All 49 layers    │     │  Final FC layer only │
  │  Weights locked   │     │  2048 → 4 classes   │
  │  (feature extrac- │     │  stage_1 / 2 / 3 / 4│
  │   tor stays fixed)│     │                     │
  └─────────┬─────────┘     └──────────┬──────────┘
            │                          │
            └────────────┬─────────────┘
                         │
                         ▼
  ┌──────────────────────────────────────────────┐
  │  ulcer_resnet_best.pth                       │
  │  Our trained pressure ulcer classifier       │
  └──────────────────────────────────────────────┘
```

**Why freeze the earlier layers?** Those layers already know how to extract meaningful visual features from images. We only need to teach the final layer to map those features to our 4 pressure ulcer stages. This dramatically reduces the amount of data and time needed.

### 3.4 Full Architecture

```
  ┌──────────────────────────────────┐
  │  Input Image   3 × 224 × 224     │
  └─────────────────┬────────────────┘
                    │
                    ▼
  ┌──────────────────────────────────┐
  │  Conv1  (7×7, 64 filters)        │
  │  + MaxPool  (3×3, stride 2)      │
  └─────────────────┬────────────────┘
                    │
                    ▼
  ┌──────────────────────────────────┐
  │  Layer 1 — 3 residual blocks     │  256 channels
  └─────────────────┬────────────────┘
                    │
                    ▼
  ┌──────────────────────────────────┐
  │  Layer 2 — 4 residual blocks     │  512 channels
  └─────────────────┬────────────────┘
                    │
                    ▼
  ┌──────────────────────────────────┐
  │  Layer 3 — 6 residual blocks     │  1024 channels
  └─────────────────┬────────────────┘
                    │
                    ▼
  ┌──────────────────────────────────┐
  │  Layer 4 — 3 residual blocks     │  2048 channels
  │  ★ Grad-CAM target layer         │
  └─────────────────┬────────────────┘
                    │
                    ▼
  ┌──────────────────────────────────┐
  │  Global Average Pooling          │  2048 values
  └─────────────────┬────────────────┘
                    │
                    ▼
  ┌──────────────────────────────────┐
  │  FC Layer   2048 → 4             │  ← only layer we train
  └─────────────────┬────────────────┘
                    │
                    ▼
  ┌──────────────────────────────────┐
  │  Softmax                         │  4 probabilities  (sum = 1.0)
  │  stage_1 / stage_2 / stage_3 / stage_4
  └──────────────────────────────────┘
```

The output is four probabilities that sum to 1.0. The highest one is the predicted stage.

### 3.5 The Training Loop

```
  ┌────────────────────────────────┐
  │          Start Epoch           │◄──────────────────────┐
  └────────────────┬───────────────┘                       │
                   │                                        │
                   ▼                                        │
  ┌────────────────────────────────┐                       │
  │  Load batch                    │◄──────────┐           │
  │  32 images + their true labels │           │           │
  └────────────────┬───────────────┘           │           │
                   │                           │           │
                   ▼                      more batches     │
  ┌────────────────────────────────┐           │           │
  │  Forward Pass                  │           │           │
  │  image → model → 4 logits      │           │           │
  └────────────────┬───────────────┘           │           │
                   │                           │           │
                   ▼                           │           │
  ┌────────────────────────────────┐           │           │
  │  Compute Loss                  │           │           │
  │  CrossEntropyLoss              │           │           │
  │  (predicted vs true label)     │           │           │
  └────────────────┬───────────────┘           │           │
                   │                           │           │
                   ▼                           │           │
  ┌────────────────────────────────┐           │           │
  │  Backward Pass                 │           │           │
  │  Calculate gradients for       │           │           │
  │  FC layer only                 │           │           │
  └────────────────┬───────────────┘           │           │
                   │                           │           │
                   ▼                           │           │
  ┌────────────────────────────────┐           │           │
  │  Adam Optimizer                ├───────────┘           │
  │  Update FC weights  lr = 0.001 │  (next batch)         │
  └────────────────┬───────────────┘                       │
                   │  (end of epoch)                        │
                   ▼                                        │
  ┌────────────────────────────────┐                       │
  │  Validation Pass               │                       │
  │  (no weight updates)           │                       │
  └────────────────┬───────────────┘                       │
                   │                                        │
                   ▼                                        │
  ┌────────────────────────────────┐                       │
  │  Compute val loss + accuracy   │                       │
  └──────────┬─────────────────────┘                       │
             │                                              │
      Val loss improved?                                    │
      │              │                                      │
     Yes             No                                     │
      │              │                                      │
      ▼              ▼                                      │
  ┌────────┐   ┌──────────────┐                            │
  │  Save  │   │ Keep current │                            │
  │ best   │   │ best weights │                            │
  │ .pth   │   └──────┬───────┘                            │
  └────┬───┘          │                                     │
       └──────┬────────┘                                    │
              │                                   more epochs
              ▼                                             │
  ┌────────────────────────────────┐                       │
  │  More epochs remaining?        ├───────────────────────┘
  └────────────────┬───────────────┘
                   │  (no more epochs)
                   ▼
  ┌────────────────────────────────┐
  │  Save ulcer_resnet_final.pth   │
  └────────────────────────────────┘
```

**Key concepts in the loop:**

| Term | Plain English |
|---|---|
| **Forward pass** | Run the image through the network, get predictions |
| **CrossEntropyLoss** | Measures how wrong the prediction is. If predicted Stage 1 with 90% confidence but true label was Stage 3, the loss is high |
| **Backward pass (backpropagation)** | Chain rule calculates how much each weight contributed to the error |
| **Adam optimizer** | Adjusts weights in the direction that reduces loss; adapts the learning rate per parameter |
| **Validation** | Run on held-out data with `torch.no_grad()` — no weight updates, just measuring real performance |
| **Checkpointing** | Save weights only when validation loss improves — prevents saving an overfitted model |

### 3.6 Hyperparameters

| Parameter | Value | Rationale |
|---|---|---|
| Learning rate | 0.001 | Standard starting point for Adam with transfer learning |
| Batch size | 32 | Fits in memory; provides stable gradient estimates |
| Epochs | 10 | Sufficient for fine-tuning a frozen backbone |
| Optimizer | Adam | Adaptive learning rate; robust to hyperparameter choice |
| Loss function | CrossEntropyLoss | Standard for multi-class classification |
| Frozen layers | All except FC | Only 2048×4 + 4 bias = ~8,200 trainable parameters |

---

## 4. Grad-CAM — Making the AI Explain Itself

### 4.1 Why Explainability Matters in Medical AI

A model that says "Stage 3 — 87% confidence" is not enough for clinical use. Clinicians need to know: *was it looking at the actual wound, or a shadow on the dressing?* Explainability:

- Builds trust: the model's attention should align with clinical intuition
- Reveals failures: if the heatmap highlights irrelevant background, the model may be using shortcuts
- Supports learning: students can see what visual features distinguish each stage

### 4.2 What is Grad-CAM?

**Gradient-weighted Class Activation Mapping (Grad-CAM)** answers: *"Which spatial regions of the image were most important for predicting this class?"*

Plain English version: we ask the model "for your Stage 3 prediction, where did you pay attention?" and it draws a heatmap over the original image.

### 4.3 The Algorithm Step by Step

```
  ┌─────────────────────────────────────────┐
  │  Input image tensor   1 × 3 × 224 × 224 │
  └────────────────────┬────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────┐
  │  Forward pass through ResNet50          │
  │  Hook captures activations at           │
  │  layer4[-1]  →  shape 1 × 2048 × 7 × 7 │
  └────────────────────┬────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────┐
  │  Get score for predicted class only     │
  │  e.g. Stage 3 score                     │
  └────────────────────┬────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────┐
  │  Backward pass from class score         │
  │  Hook captures gradients at             │
  │  layer4[-1]  →  shape 1 × 2048 × 7 × 7 │
  └────────────────────┬────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────┐
  │  Global average pool the gradients      │
  │  α = mean over 7×7 spatial dims         │
  │  Result: 2048 importance weights        │
  │  (one weight per feature channel)       │
  └────────────────────┬────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────┐
  │  Weighted sum of activation maps        │
  │  CAM = Σ ( α_k  ×  activation_k )       │
  │  Result: 7 × 7 attention map            │
  └────────────────────┬────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────┐
  │  ReLU — keep only positive values       │
  │  Resize to 224 × 224                    │
  │  Normalize to range 0 – 1              │
  └────────────────────┬────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────┐
  │  Apply Jet colormap                     │
  │  Blue = ignored  /  Red = high attention│
  └────────────────────┬────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────┐
  │  Blend with original image              │
  │  40% heatmap  +  60% original           │
  └────────────────────┬────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────┐
  │  PNG overlay encoded as base64          │
  │  Returned in API response               │
  └─────────────────────────────────────────┘
```

### 4.4 Why Layer 4 (the Last Convolutional Layer)?

ResNet50 has four groups of residual blocks (layer1–layer4). We target **`layer4[-1]`** — the very last convolutional block — because:

- **Earlier layers** detect low-level features (edges, colours) — spatially precise but semantically meaningless
- **Later layers** detect high-level concepts (wound texture, necrotic tissue patterns) — exactly what we want highlighted
- The last conv layer has the best combination of **semantic richness** (knows what it's looking at) and **spatial resolution** (7×7 grid, upsized to 224×224)

### 4.5 Reading the Heatmap

| Colour | Meaning |
|---|---|
| **Red / warm** | Model paid strong attention here when making its decision |
| **Green / yellow** | Moderate attention |
| **Blue / cool** | Model largely ignored this region |

If the heatmap concentrates red over the actual wound area, that is a sign the model is making decisions for the right reasons. Red over background or a medical device is a warning sign.

---

## 5. RAG — Giving the AI Medical Knowledge

### 5.1 The Problem with a Plain LLM

A small local language model like `llama3.2:1b` knows general facts but:
- May hallucinate clinical details it doesn't know
- Has limited training data on niche medical topics
- Cannot cite sources

**Retrieval-Augmented Generation (RAG)** solves this by giving the model a private knowledge base to look up before answering.

### 5.2 RAG in One Sentence

> "Before answering, search a database of trusted medical text for relevant passages, then give those passages to the LLM as context."

### 5.3 The Components

#### Component 1 — The Knowledge Source (PDF)
```
data/knowledge_base/Pressure ulcer - Wikipedia.pdf
```
A comprehensive Wikipedia article on pressure ulcers. It covers staging criteria, pathophysiology, risk factors, prevention, and treatment.

#### Component 2 — Chunking the PDF

The PDF is too long to fit in an LLM's context window. We split it into overlapping chunks:

```
┌─────────── chunk 1 ───────────┐
│  ...text... (1000 characters) │
└──────────────────┬────────────┘
               200 char overlap
          ┌────┴──────────────────────┐
          │     chunk 2 (1000 chars)  │
          └───────────────────────────┘
```

**Why overlap?** A sentence that falls near a chunk boundary would otherwise be split across two chunks, losing context. The 200-character overlap ensures boundary sentences appear fully in at least one chunk.

#### Component 3 — Embeddings (Turning Text into Numbers)

To find relevant chunks for a query, we need to measure **semantic similarity** — not just keyword matching. We use `all-MiniLM-L6-v2`, a small HuggingFace model that converts any text into a **384-dimensional vector** (a list of 384 numbers).

```
"Stage 2 pressure ulcer treatment"  →  [0.12, -0.34, 0.87, ... 384 numbers]
"Partial thickness skin loss wound" →  [0.11, -0.31, 0.85, ... 384 numbers]
                                                     ↑ similar vectors = similar meaning
```

Every chunk from the PDF is converted to a vector and stored. At query time, the query is also embedded and the closest chunks are returned.

#### Component 4 — ChromaDB (The Vector Database)

ChromaDB stores all chunk vectors on disk and provides fast similarity search:

```
data/knowledge_base/chroma_db/   ← all embeddings stored here
```

On first run, ChromaDB reads the PDF, chunks it, embeds all chunks, and saves them. On subsequent runs it loads from disk instantly — no re-processing needed.

#### Component 5 — Ollama + llama3.2:1b (The LLM)

Ollama runs language models locally on your CPU/GPU — no internet, no API key, no cost. `llama3.2:1b` is a 1-billion parameter model: fast, lightweight, and sufficient for structured clinical summaries.

- Temperature: 0.2 (very low → conservative, factual, less creative hallucination)
- Context: last 10 chat messages included for conversation awareness

### 5.4 The Full RAG Pipeline

```
  ┌──────────────────────────────────────────────────┐
  │  User query + stage context                      │
  │  e.g. "Stage 2 Pressure Ulcer. What does...?"   │
  └────────────────────┬─────────────────────────────┘
                       │
                       ▼
  ┌──────────────────────────────────────────────────┐
  │  Embed query with all-MiniLM-L6-v2               │
  │  Text  →  384-dimensional vector                 │
  └────────────────────┬─────────────────────────────┘
                       │
                       ▼
  ┌──────────────────────────────────────────────────┐
  │  ChromaDB similarity search                      │
  │  Compare query vector to all stored PDF chunks   │
  │  Return top-3 closest matches                    │
  └────────────────────┬─────────────────────────────┘
                       │
                       ▼
  ┌──────────────────────────────────────────────────┐
  │  Retrieved text chunks  (~3000 chars total)      │
  │  from the Wikipedia pressure ulcer article       │
  └────────────────────┬─────────────────────────────┘
                       │
                       ▼
  ┌──────────────────────────────────────────────────┐
  │  Build prompt:                                   │
  │  • Role: wound-care specialist                   │
  │  • Stage prediction + confidence score           │
  │  • Retrieved knowledge chunks                    │
  │  • Last 10 chat messages (if any)                │
  │  • User's current question                       │
  └────────────────────┬─────────────────────────────┘
                       │
                       ▼
  ┌──────────────────────────────────────────────────┐
  │  Ollama  —  llama3.2:1b  (runs locally)          │
  │  temperature = 0.2  (factual, conservative)      │
  └────────────────────┬─────────────────────────────┘
                       │
                       ▼
  ┌──────────────────────────────────────────────────┐
  │  Clinician-style answer returned to frontend     │
  └──────────────────────────────────────────────────┘
```

### 5.5 Diagnosis Report vs Chat — Two Different Prompts

**Diagnosis report** (generated once, at prediction time):
- Structured prompt asking for: Description, Risks, Care & Treatment, What to Avoid
- No chat history (first contact)
- Output is displayed as a formatted clinical report

**Chat** (follow-up questions):
- Includes full chat history (up to last 10 exchanges)
- User's question + detection context + retrieved chunks combined
- Output is a conversational, direct clinical answer

---

## 6. How Everything Connects

### 6.1 Complete End-to-End Flow

```
  ╔══════════════════════════════════════════════════╗
  ║         REACT FRONTEND  (port 5173)              ║
  ║  User uploads image                              ║
  ╚══════════════════════════╦═══════════════════════╝
                             │  POST /api/predict
                             │  (multipart image file)
                             ▼
  ╔══════════════════════════════════════════════════╗
  ║         FASTAPI BACKEND  (port 8000)             ║
  ║                                                  ║
  ║  ┌──────────────┐  ┌───────────┐  ┌──────────┐  ║
  ║  │   ResNet50   │  │  Grad-CAM │  │   RAG    │  ║
  ║  │  Stage +     │  │  Heatmap  │  │ Pipeline │  ║
  ║  │  confidence  │  │  PNG b64  │  │ Report   │  ║
  ║  └──────┬───────┘  └─────┬─────┘  └────┬─────┘  ║
  ║         └────────────────┴─────────────┘         ║
  ╚══════════════════════════╦═══════════════════════╝
                             │  JSON response:
                             │  { stage, confidence,
                             │    heatmap_base64, report }
                             ▼
  ╔══════════════════════════════════════════════════╗
  ║         REACT FRONTEND                           ║
  ║  Shows: stage badge + heatmap + report           ║
  ║  User clicks "Chat with AI"                      ║
  ╚══════════════════════════╦═══════════════════════╝
                             │  POST /api/chat
                             │  (message + stage + history)
                             ▼
  ╔══════════════════════════════════════════════════╗
  ║         FASTAPI BACKEND  (port 8000)             ║
  ║                                                  ║
  ║  ┌────────────────────────────────────────────┐  ║
  ║  │  RAG Pipeline                              │  ║
  ║  │  ChromaDB search → Prompt → Ollama         │  ║
  ║  └────────────────────────────────────────────┘  ║
  ╚══════════════════════════╦═══════════════════════╝
                             │  { answer_text }
                             ▼
  ╔══════════════════════════════════════════════════╗
  ║         REACT FRONTEND                           ║
  ║  Answer shown in chat — user can ask again       ║
  ╚══════════════════════════════════════════════════╝
```

### 6.2 API Contracts

**`POST /api/predict`**
- Input: multipart form with image file
- Output:
  ```json
  {
    "stage_prediction": "stage_2",
    "confidence": 84.3,
    "heatmap_overlay_png_base64": "iVBORw0KGgo...",
    "diagnosis_report_text": "## Stage 2 Pressure Ulcer\n..."
  }
  ```

**`POST /api/chat`**
- Input:
  ```json
  {
    "message": "What dressing is recommended?",
    "stage_prediction": "stage_2",
    "confidence": 84.3,
    "diagnosis_report_text": "...",
    "chat_history": [{"role": "user", "content": "..."}, ...]
  }
  ```
- Output:
  ```json
  { "answer_text": "For Stage 2 ulcers, hydrocolloid or foam dressings..." }
  ```

### 6.3 Startup Sequence

When the backend starts (`uvicorn backend.main:app`), before accepting any request it:

1. Loads `models/class_names.json` → knows the 4 class labels
2. Builds ResNet50 architecture → loads weights from `models/ulcer_resnet_best.pth`
3. Sets model to `eval()` mode → disables dropout/batchnorm training behaviour
4. Initialises ChromaDB → loads or builds vector embeddings from the PDF
5. Stores everything in `app.state` → shared across all requests without re-loading

---

## 7. Limitations & Future Work

### Current Limitations

| Limitation | Detail |
|---|---|
| **Text-only LLM** | `llama3.2:1b` cannot see images. The heatmap is displayed in the UI but the AI chatbot only receives a text description of the stage, not the visual. |
| **Dataset size** | Performance is bounded by the number and diversity of training images. Small datasets risk overfitting to specific wound presentations. |
| **Not a clinical tool** | This system is for educational and research purposes. It must not be used to make or replace clinical diagnoses. |
| **Single model** | One ResNet50 for all four stages. A cascade or ensemble approach might improve boundary cases (e.g., Stage 2 vs 3). |
| **No confidence calibration** | The softmax confidence score is not calibrated — 84% does not statistically mean "correct 84% of the time." |

### Future Directions

- **Vision-capable LLM**: Use `llava` or `llama3.2-vision` via Ollama to let the chatbot actually analyse the heatmap image
- **More training data**: Augment with public wound care datasets (e.g., Medetec, MICCAI challenge datasets)
- **Fine-tune all layers**: Unfreeze later residual blocks with a lower learning rate for the convolutional layers
- **Confidence calibration**: Apply temperature scaling post-training for calibrated probabilities
- **Multi-task learning**: Simultaneously predict stage and wound area percentage
- **Mobile deployment**: Quantise the ResNet50 model for edge inference on a tablet at bedside
