# StageCoach 3D — Multimodal AI Presentation & Defense Coaching Platform

[![CI](https://github.com/AnkjoD/StageCouch3D/actions/workflows/ci.yml/badge.svg)](https://github.com/AnkjoD/StageCouch3D/actions/workflows/ci.yml)

**StageCoach 3D** is an end-to-end multimodal AI presentation, thesis defense, and interview coaching platform. It streams live microphone audio, webcam video, and slide/report PDFs over WebSocket to evaluate both **delivery** (prosody, articulation WPM, 3D head-pose/iris gaze, slide alignment) and **content substance** (claim–evidence–fluff classification, RAG contradiction detection against `report.pdf`, Claim–Evidence Graph, and a local LLM-powered 3D/Live2D jury).

- **Live Demo Video:** https://youtu.be/t7Bti88t_WQ

---

## Architecture Overview

```mermaid
flowchart TD
    IN["WebSocket Inputs: 16kHz Audio + Webcam (2-3 FPS) + Slides PDF + Report PDF"]
    IN --> S1["Stream 1: Audio DSP + Faster-Whisper (CUDA)<br/>Silence Gate (-42 dB), F0 Semitone, Articulation WPM, Disfluencies"]
    IN --> S2["Stream 2: Vision 3D<br/>MediaPipe 468 FaceMesh + solvePnP (Yaw/Pitch/Roll) + Iris Tracking"]
    IN --> S3["Stream 3: Slide Alignment & Visual CV<br/>PyMuPDF + Layout CV (Diagram/Chart Detection) + ROUGE-L + MiniLM (+ Optional CLIP/VLM)"]
    IN --> S4["Stream 4: Content Critic (RAG)<br/>Dense Retrieval vs report.pdf, Claim/Evidence/Fluff, Numeric & Polarity Contradictions"]
    S1 --> FUSE["Multimodal Fusion MLP (6 -> 1) + Split Conformal (90% Coverage)<br/>+ Counterfactual XAI + XAI Timeline"]
    S2 --> FUSE
    S3 --> FUSE
    FUSE --> OUT["2-Axis Matrix (45% Delivery + 55% Content) + SQLite PBKDF2 Auth"]
    S4 --> JURY["3D / Live2D Jury (Local Ollama Qwen / Gemini)<br/>3 Role-Grounded Defense Questions & Live Answer Grading"]
    OUT --> JURY
```

---

## Verified Benchmarks

| Component | Metric / Result | Notes |
|---|---|---|
| **Multimodal Fusion MLP** | **87.75% Macro-F1**, `MAE = 0.0369`, `R² = 0.855` | Outperforms single-modality baselines (42–48% Macro-F1) |
| **Split Conformal Prediction** | **90.2% empirical coverage**, `q90 = 0.0611` | Distribution-free uncertainty interval (`±6.1 pts / 100`) |
| **SciDuet Real-Talk Benchmark** | **95.2%** good elaboration, **98.2%** parrot detection | Evaluated on 6 real ACL conference talks |
| **Defense Q&A Grader** | **Pearson `r = 0.989`** vs. human rubric | Rejects off-topic & fabricated-metric answers |
| **Bilingual Argument Classifier** | **75.29% Macro-F1** (`+34.78%` over `40.51%` regex baseline) | Evaluated on `n=1,200` unseen `PubMed 20k RCT` sentences + VI/EN pitch data |

---

## Quickstart

### Option 1: Docker Compose (Recommended)
```bash
docker compose up --build
```
- Frontend (Nginx + Reverse Proxy): `http://127.0.0.1:5173`
- Backend (FastAPI + SQLite Volume): `http://127.0.0.1:8000`

### Option 2: Local Development
**Backend (Python 3.11+):**
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -e .
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Frontend (Node 20+):**
```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

### Optional Environment Variables
- `STAGECOACH_OLLAMA_MODEL` (default `qwen3.5:4b`): Local Ollama LLM for 3D jury Q&A generation and answer grading.
- `STAGECOACH_OLLAMA_VLM`: Local Ollama VLM (e.g., `qwen2.5vl`) for automatic chart/diagram captioning.
- `STAGECOACH_ENABLE_CLIP=1`: Enable optional CLIP image-text similarity in slide alignment.
- `GEMINI_API_KEY`: Optional Gemini API key for cloud LLM/Vision fallback.
- `HF_HUB_OFFLINE=1`: Run completely offline using locally cached HuggingFace models.
