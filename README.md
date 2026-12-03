# deepfake-detector

A deepfake detection pipeline that fuses five independent signal agents —
visual artifacts, temporal consistency, frequency-domain anomalies,
audio-visual sync, and a trained cross-model "universal" signal — into a
single verdict via a LangGraph fusion graph.

**Developer:** Sourav (B.Tech EEIOT, J.C. Bose University YMCA, Faridabad)

## Current result

The Universal agent's 5-feature fused score reaches **0.8354 ROC-AUC** on a
genuinely held-out 102-video test set never touched during fitting — up from
0.6549 in the prior round. This is the strongest, best-validated signal in
the pipeline.

| Method | Overall AUC | SDFVD-clean AUC | Synth-vs-real AUC |
|---|---|---|---|
| GenD alone | 0.7208 | 0.8957 | 0.6595 |
| GenConViT alone | 0.7390 | 0.6961 | 0.7540 |
| Fused-Avg (untrained) | 0.7837 | 0.8934 | 0.7452 |
| Fused-Max (untrained) | 0.7660 | 0.8753 | 0.7278 |
| **Fused-LR (trained, production)** | **0.8354** | 0.8730 | **0.8222** |

All numbers are from the permanent leak-free tune(154)/test(102) split
(`eval_data/split_assignment.csv`); the test set was scored exactly once.

## Architecture

Five agents fused via LangGraph (`VideoLoader` → `Preprocessor` →
fusion graph → verdict):

1. **Visual** — EfficientNet-B4 (50%) + XceptionNet (35%) + CLIP (15%),
   fixed-weight combination.
2. **Temporal** — optical flow + landmark jitter + frame differencing, with
   a face-independent fallback.
3. **Frequency** — FFT spikes + DCT 8×8 grid + cross-channel RGB
   correlation.
4. **Audio-Visual Sync** — Wav2Vec2 phoneme-viseme alignment + MAR geometry
   + RMS cross-correlation.
5. **Universal** — a trained 5-feature logistic-regression head: CLIP +
   FFT + CNNDetection-ResNet50 (in-house) **+ GenD + GenConViT** (pretrained,
   external). This is the pipeline's best-validated signal.

GenD and GenConViT run as **subprocess calls into two isolated virtual
environments** rather than being imported directly, because their required
torch versions (2.8.0 and 2.15.0 respectively) conflict with the main
pipeline's `venv312` (torch 2.4.1 CPU+DirectML) and with each other.

Exposed via FastAPI + Celery/Redis async job queue, consumed by a Next.js
frontend, with downloadable PDF reports (ReportLab/Matplotlib).

## Environment setup

Main pipeline (`venv312`) — version-locked for DirectML compatibility, do
not upgrade without retesting:
```
torch==2.4.1+cpu
torchvision==0.19.1
torchaudio==2.4.1
torch-directml==0.2.5.dev240914
numpy==1.26.4
mediapipe==0.10.18
```

Two additional isolated venvs power the Universal agent's external models
and must **not** be merged into `venv312`:

- `experiments/gend_test/.venv_gend` — torch 2.8.0, transformers 4.56.2.
  Runs GenD (`yermandy/GenD_CLIP_L_14` on Hugging Face) with RetinaFace
  face-cropping.
- `experiments/genconvit_test/.venv_genconvit` — torch 2.15.0, mediapipe
  0.10.18, albumentations, decord, timm. Runs GenConViT
  (`Deressa/GenConViT` checkpoints), using MediaPipe for face detection
  (swapped in for the original `dlib`/`face_recognition`, which requires
  Visual Studio C++ Build Tools to install on Windows).

## Running evaluation

```powershell
cd backend
venv312\Scripts\Activate.ps1
python evaluation\run_eval.py
```

The pipeline runs one video at a time, synchronously. Expect roughly
88 seconds per video with the Universal agent's GenD/GenConViT subprocess
calls included (dominated by model-reload overhead on each call — there is
no persistent model server yet).

## Known limitations

- **`helios`** (a SynthForensics T2V generator) is essentially undetectable
  by GenD, GenConViT, and their fusion alike (best accuracy ~25%, best AUC
  0.5357). Documented, not solved.
- **Decision thresholds** (currently 0.2364/0.2964) were tuned against the
  old 3-feature Universal score and need recalibrating against the new
  5-feature score distribution.
- **No persistent model server** for GenD/GenConViT — each subprocess call
  reloads model weights from scratch. Acceptable for this project's scale
  (no batching is lost since the pipeline already runs one video at a
  time); worth revisiting only if live-demo latency becomes a real
  constraint.
- **Visual agent** still uses fixed-weight combination rather than a
  trained head — architecturally the weakest of the five agents, though
  less load-bearing now that Universal carries more signal.

## Methodology note

Only results from the permanent leak-free tune(154)/test(102) split count
as real generalization estimates. The 5-feature logistic-regression
combiner was fit on the 154-video tune set only (5-fold CV AUC 0.8799) and
evaluated exactly once on the untouched 102-video test set — the 0.8354
figure above is that one evaluation, not a re-optimized number.
