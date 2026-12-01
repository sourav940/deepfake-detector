# Deepfake Detection Evaluation Report

**Total Processed Videos:** 3  
**Results Source:** `eval_results\sanity_results.csv`  

## 1. Dataset Breakdown & Execution Counts

| Label | Source | Count |
|---|---|---|
| fake | synthforensics | 3 |

* **Total Pipeline Errors:** 0

### Per-Agent Skipped Counts
| Agent | Skipped Videos | Active Rate |
|---|---|---|
| visual | 0 | 100.0% |
| temporal | 2 | 33.3% |
| frequency | 0 | 100.0% |
| audio | 2 | 33.3% |
| universal | 0 | 100.0% |

## 2. Overall Fused Score Performance

| Class | Count | Mean | Std | 25% | Median | 75% |
|---|---|---|---|---|---|---|
| **Fake** | 3 | 0.2314 | 0.0877 | 0.1695 | 0.1772 | 0.2661 |

**Fused Overall ROC-AUC:** `N/A`

## 3. Per-Agent ROC-AUC (Active Rows Only)

| Agent | N (Real) | N (Fake) | Mean (Real) | Mean (Fake) | ROC-AUC | Status |
|---|---|---|---|---|---|---|
| **visual** | 0 | 3 | N/A | 0.5066 | **N/A** | N/A |
| **temporal** | 0 | 3 | N/A | 0.3195 | **N/A** | N/A |
| **frequency** | 0 | 3 | N/A | 0.1137 | **N/A** | N/A |
| **audio** | 0 | 3 | N/A | 0.5757 | **N/A** | N/A |
| **universal** | 0 | 3 | N/A | 0.1273 | **N/A** | N/A |

## 4. Per-Sub-Signal Diagnostics & AUC (>= 80% Presence)

| Sub-Signal (Agent / Metric) | Presence | Valid N | ROC-AUC | |AUC - 0.5| | Direction |
|---|---|---|---|---|---|

## 5. Classification Confusion Matrix & Threshold Tuning

### Current Rule Breakdown (FAKE >= 0.65, REAL < 0.35, else SUSPICIOUS)
| True Label | Total | Pred: REAL | Pred: SUSPICIOUS | Pred: FAKE | Non-Real Rate |
|---|---|---|---|---|---|
| **Real** | 0 | 0 | 0 | 0 | 0.0% |
| **Fake** | 3 | 2 | 1 | 0 | 33.3% |

### Optimal Single Decision Boundary (Youden's J Index)
* **Optimal Threshold:** `0.5000`
* **Accuracy at Optimal Threshold:** `0.0%`
* **True Positive Rate (Detection Rate):** `0.0%`
* **False Positive Rate:** `0.0%`

## 6. Granular Breakdown by Source & Generator

### Performance by Source
| Source | Label | Count | Mean Score | Std | Fused AUC | Best Thr (Youden) | Best Acc |
|---|---|---|---|---|---|---|---|
| synthforensics | Fake | 3 | 0.2314 | 0.0877 | N/A (single class) | - | - |

### SynthForensics Generator Scores & Detection Rates
| Generator | Videos | Mean Score | Std | Pred FAKE | Pred SUSP | Pred REAL | Recall (Non-Real) |
|---|---|---|---|---|---|---|---|
| `ltx_2-3` | 1 | 0.3551 | 0.0000 | 0 | 1 | 0 | **100.0%** |
| `self-forcing` | 1 | 0.1619 | 0.0000 | 0 | 0 | 1 | **0.0%** |
| `wan2-1` | 1 | 0.1772 | 0.0000 | 0 | 0 | 1 | **0.0%** |

## 7. Model-Assisted Weight Calibration (Indicative Only)

*Insufficient sample diversity for 5-fold logistic regression.*

## 8. Runtime & Latency Performance

| Source | N | Mean Time (s) | Median Time (s) | Min Time (s) | Max Time (s) |
|---|---|---|---|---|---|
| synthforensics | 3 | 24.56s | 31.37s | 7.40s | 34.91s |

## 9. Confound Analysis & Within-Source Benchmark

### Video Encoding & Format Profile Across Datasets
| Source | Label | Videos | Codec(s) | Mean Res | FPS Range | Audio Available | Mean Duration |
|---|---|---|---|---|---|---|---|
| synthforensics | fake | 3 | mp4 | ~480x832 | 16.0–24.0 | 1/3 (33%) | 5.06s |

### Clean Within-Source Benchmark: SDFVD Only (Real vs Fake)
* **SDFVD Dataset Total Videos:** 0 (53 Real, 53 Fake)
* **Format Parity:** Both Real and Fake in SDFVD share the identical MPEG-4 codec, 30.0 FPS, matched resolutions, and zero audio.
* **Within-Source ROC-AUC:** `N/A`
* **Best Decision Threshold:** `0.5000`
* **Within-Source Accuracy:** `0.0%` (TPR: `0.0%`, FPR: `0.0%`)

**Per-Agent AUC within SDFVD:**
| Agent | Real N | Fake N | Real Mean | Fake Mean | SDFVD AUC |
|---|---|---|---|---|---|
| **visual** | 0 | 0 | nan | nan | **N/A** |
| **temporal** | 0 | 0 | nan | nan | **N/A** |
| **frequency** | 0 | 0 | nan | nan | **N/A** |
| **audio** | 0 | 0 | nan | nan | **N/A** |
| **universal** | 0 | 0 | nan | nan | **N/A** |