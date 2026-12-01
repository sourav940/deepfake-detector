# deepfake-detector

> An open-source, multi-signal deepfake detection system that analyzes video from five independent angles — visual, temporal, frequency, audio-visual sync, and a universal cross-domain signal — and fuses them into a single, explainable verdict.

---

## Overview

**DeepGuard** is a research-grade deepfake detection pipeline built around a simple idea: no single detector generalizes well across every kind of manipulated video, so don't rely on one. Instead of a single black-box classifier, the system runs five independent detection agents on each video and fuses their scores through a weighted decision graph, producing a REAL / SUSPICIOUS / FAKE verdict along with a downloadable PDF report explaining which signals contributed and why.

The project is built and evaluated with a deliberately strict methodology: every accuracy number reported is measured on a held-out test set that is never touched during tuning, to avoid the common trap of over-claiming performance that was accidentally measured on the same data used to tune it.

> This is an evolving research project, not a finished, production-ready fraud-detection tool. Current validated performance (held-out, leak-free) is modest — see **Current Status** below — and is reported honestly rather than inflated.

## Features

### Multi-Agent Fusion Pipeline
Five independent agents analyze each video in parallel:
- **Visual** — EfficientNet-B4 + XceptionNet + CLIP, focused on face-level artifacts.
- **Temporal** — optical flow, landmark jitter, and frame differencing, with a face-independent full-frame fallback for non-face video.
- **Frequency** — FFT spike detection, DCT grid analysis, and cross-channel correlation.
- **Audio-Visual Sync** — phoneme-viseme alignment (Wav2Vec2), mouth-aspect-ratio geometry, and RMS cross-correlation.
- **Universal** — CLIP scene-similarity, global FFT, and a CNN-based forgery detector, calibrated with a trained logistic-regression head.

A LangGraph-based fusion layer combines agent outputs using context-aware weight profiles (e.g. videos with no detectable face route through a different weighting than face-centric video) and produces a three-tier verdict rather than a single hard cutoff.

### Async Analysis Pipeline
Submit a video and get a job ID back immediately; analysis runs asynchronously via a Celery + Redis queue so the API stays responsive on longer videos.

### Downloadable PDF Reports
Every completed analysis produces a report with a verdict-colored summary, a radar chart of per-agent contributions, a timeline view, and a technical appendix — generated with ReportLab and Matplotlib.

### Rigorous, Leak-Free Evaluation
Accuracy and ROC-AUC figures are measured on a permanent, stratified, grouped train/test split with zero data leakage between tuning and held-out evaluation — documented in full in the project's evaluation history, including honest write-ups of what didn't work (e.g. overfit calibration attempts, dataset-source confounds) alongside what did.

---

## Current Status

| Metric | Value |
|---|---|
| Overall fused ROC-AUC (held-out) | 0.6549 |
| Face-swap detection, same-source AUC (held-out) | 0.6281 |
| Non-face video detection | Experimental — signal is currently confounded with dataset source and not yet validated as genuine forgery detection |

This is a real, modest, honestly-measured detector — not a solved problem. It's a strong foundation with a documented, reproducible evaluation methodology, not a claim of production-level accuracy.

---

## Getting Started

Follow these instructions to get a copy of the project up and running on your local machine for development and testing purposes.

### Prerequisites

Make sure you have Node.js, npm, and Python 3.12 installed on your system.

### Local Installation & Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/deepfake-detector.git
   cd deepfake-detector
   ```

2. **Backend Setup & Development**
   Set up the Python environment, configure environment variables, and start the FastAPI server:
   ```bash
   # Navigate to backend
   cd backend

   # Create virtual environment
   python -m venv venv312
   # On Windows:
   venv312\Scripts\Activate.ps1
   # On Mac/Linux:
   source venv312/bin/activate

   # Install dependencies
   pip install -r requirements.txt

   # Start Redis (required for the Celery job queue)
   # e.g. via Docker: docker run -p 6379:6379 redis

   # Start the FastAPI server using Uvicorn
   python -m uvicorn api.main:app --reload
   ```

3. **Frontend Setup & Development**
   Install the required Node packages and start the Next.js development server:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

4. **Verify the Installation**
   Open your browser and navigate to the local address provided in your terminal (usually `http://localhost:3000` for the frontend). Ensure the backend is running on `http://localhost:8000`.

---

## Evaluation

The full, chronological evaluation history — including the leak-free tune/test split methodology, every bug found and fixed, and an honest accounting of what's validated versus still experimental — is maintained separately and expanded as the project develops.
