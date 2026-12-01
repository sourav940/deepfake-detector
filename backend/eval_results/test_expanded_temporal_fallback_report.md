# Deepfake Detection Evaluation Report

**Total Processed Videos:** 102  
**Results Source:** `eval_results\test_expanded_temporal_fallback_results.csv`  

## 1. Dataset Breakdown & Execution Counts

| Label | Source | Count |
|---|---|---|
| fake | sdfvd | 21 |
| fake | synthforensics | 60 |
| real | sdfvd | 21 |

* **Total Pipeline Errors:** 0

### Per-Agent Skipped Counts
| Agent | Skipped Videos | Active Rate |
|---|---|---|
| visual | 71 | 30.4% |
| temporal | 0 | 100.0% |
| frequency | 0 | 100.0% |
| audio | 99 | 2.9% |
| universal | 0 | 100.0% |

## 2. Overall Fused Score Performance

| Class | Count | Mean | Std | 25% | Median | 75% |
|---|---|---|---|---|---|---|
| **Real** | 21 | 0.2077 | 0.0668 | 0.1567 | 0.1973 | 0.2649 |
| **Fake** | 81 | 0.2329 | 0.0674 | 0.1805 | 0.2331 | 0.2832 |

**Fused Overall ROC-AUC:** **`0.6017`**

## 3. Per-Agent ROC-AUC (Active Rows Only)

| Agent | N (Real) | N (Fake) | Mean (Real) | Mean (Fake) | ROC-AUC | Status |
|---|---|---|---|---|---|---|
| **visual** | 21 | 81 | 0.4946 | 0.4969 | **0.5944** | Normal |
| **temporal** | 21 | 81 | 0.4048 | 0.5343 | **0.6508** | Normal |
| **frequency** | 21 | 81 | 0.1164 | 0.1248 | **0.5397** | Normal |
| **audio** | 21 | 81 | 0.5000 | 0.5082 | **0.5185** | Normal |
| **universal** | 21 | 81 | 0.1270 | 0.1306 | **0.5291** | Normal |

## 4. Per-Sub-Signal Diagnostics & AUC (>= 80% Presence)

| Sub-Signal (Agent / Metric) | Presence | Valid N | ROC-AUC | |AUC - 0.5| | Direction |
|---|---|---|---|---|---|
| `frequency__dct_mid_ratio` | 100.0% | 102 | **0.7287** | 0.2287 | Normal |
| `temporal__mean_frame_diff` | 99.0% | 101 | **0.2851** | 0.2149 | ⚠️ **INVERTED** |
| `temporal__mean_flow_magnitude` | 98.0% | 100 | **0.2929** | 0.2071 | ⚠️ **INVERTED** |
| `temporal__temporal_diff_score` | 100.0% | 102 | **0.2945** | 0.2055 | ⚠️ **INVERTED** |
| `temporal__flow_variance` | 98.0% | 100 | **0.3177** | 0.1823 | ⚠️ **INVERTED** |
| `universal__fft_score` | 100.0% | 102 | **0.6570** | 0.1570 | Normal |
| `frequency__mean_pearson_rgb` | 100.0% | 102 | **0.6276** | 0.1276 | Normal |
| `frequency__cross_channel_score` | 100.0% | 102 | **0.6261** | 0.1261 | Normal |
| `frequency__corr_mean` | 100.0% | 102 | **0.6261** | 0.1261 | Normal |
| `temporal__optical_flow_score` | 100.0% | 102 | **0.6190** | 0.1190 | Normal |
| `frequency__dct_high_ratio` | 100.0% | 102 | **0.6052** | 0.1052 | Normal |
| `temporal__landmark_score` | 100.0% | 102 | **0.5967** | 0.0967 | Normal |
| `universal__cnn_logit_min` | 100.0% | 102 | **0.5967** | 0.0967 | Normal |
| `frequency__n_frames_used` | 100.0% | 102 | **0.5717** | 0.0717 | Normal |
| `frequency__n_crops` | 100.0% | 102 | **0.5717** | 0.0717 | Normal |
| `frequency__valid_crops` | 100.0% | 102 | **0.5717** | 0.0717 | Normal |
| `universal__n_frames` | 100.0% | 102 | **0.5717** | 0.0717 | Normal |
| `universal__cnn_n_crops` | 100.0% | 102 | **0.5717** | 0.0717 | Normal |
| `universal__clip_score` | 100.0% | 102 | **0.4389** | 0.0611 | ⚠️ **INVERTED** |
| `temporal__n_frames` | 100.0% | 102 | **0.4483** | 0.0517 | ⚠️ **INVERTED** |
| `universal__cnn_logit_mean` | 100.0% | 102 | **0.5467** | 0.0467 | Normal |
| `frequency__dct_score` | 100.0% | 102 | **0.5367** | 0.0367 | Normal |
| `frequency__dct_mean` | 100.0% | 102 | **0.5367** | 0.0367 | Normal |
| `temporal__valid_frames` | 100.0% | 102 | **0.4715** | 0.0285 | ⚠️ **INVERTED** |
| `frequency__dct_ratio_mean` | 100.0% | 102 | **0.5262** | 0.0262 | Normal |
| `frequency__fft_score` | 100.0% | 102 | **0.5062** | 0.0062 | Normal |
| `frequency__spike_mean` | 100.0% | 102 | **0.5062** | 0.0062 | Normal |
| `universal__cnn_logit_max` | 100.0% | 102 | **0.5026** | 0.0026 | Normal |
| `universal__cnn_score` | 100.0% | 102 | **0.4976** | 0.0024 | ⚠️ **INVERTED** |
| `universal__cnn_prob_mean` | 100.0% | 102 | **0.4976** | 0.0024 | ⚠️ **INVERTED** |
| `universal__face_ratio` | 100.0% | 102 | **0.5000** | 0.0000 | Normal |

## 5. Classification Confusion Matrix & Threshold Tuning

### Current Rule Breakdown (FAKE >= 0.65, REAL < 0.35, else SUSPICIOUS)
| True Label | Total | Pred: REAL | Pred: SUSPICIOUS | Pred: FAKE | Non-Real Rate |
|---|---|---|---|---|---|
| **Real** | 21 | 14 | 4 | 3 | 33.3% |
| **Fake** | 81 | 42 | 24 | 15 | 48.1% |

### Optimal Single Decision Boundary (Youden's J Index)
* **Optimal Threshold:** `0.1839`
* **Accuracy at Optimal Threshold:** `67.6%`
* **True Positive Rate (Detection Rate):** `72.8%`
* **False Positive Rate:** `52.4%`

## 6. Granular Breakdown by Source & Generator

### Performance by Source
| Source | Label | Count | Mean Score | Std | Fused AUC | Best Thr (Youden) | Best Acc |
|---|---|---|---|---|---|---|---|
| sdfvd | Real | 21 | 0.2077 | 0.0668 | 0.6190 | - | - |
| sdfvd | Fake | 21 | 0.2321 | 0.0652 | 0.6190 | 0.1805 | 61.9% |
| synthforensics | Fake | 60 | 0.2331 | 0.0681 | N/A (single class) | - | - |

### SynthForensics Generator Scores & Detection Rates
| Generator | Videos | Mean Score | Std | Pred FAKE | Pred SUSP | Pred REAL | Recall (Non-Real) |
|---|---|---|---|---|---|---|---|
| `cogvideox` | 8 | 0.2093 | 0.0574 | 1 | 2 | 5 | **37.5%** |
| `daVinci-MagiHuman` | 8 | 0.2680 | 0.0799 | 2 | 3 | 3 | **62.5%** |
| `helios` | 8 | 0.2484 | 0.0506 | 2 | 3 | 3 | **62.5%** |
| `ltx_2-3` | 8 | 0.2699 | 0.0792 | 4 | 2 | 2 | **75.0%** |
| `magi-1` | 8 | 0.2262 | 0.0390 | 0 | 3 | 5 | **37.5%** |
| `self-forcing` | 4 | 0.1831 | 0.0407 | 0 | 1 | 3 | **25.0%** |
| `skyreels-v2` | 8 | 0.2217 | 0.0826 | 2 | 2 | 4 | **50.0%** |
| `wan2-1` | 8 | 0.2134 | 0.0438 | 0 | 2 | 6 | **25.0%** |

## 7. Model-Assisted Weight Calibration (Indicative Only)

* **Evaluation Method:** Stratified 5-Fold Cross-Validation Logistic Regression
* **Mean Cross-Validated AUC:** `0.6014` (std: `0.0786`)
* **Sample Size (N):** 102

**Learned Coefficients & Normalized Non-Negative Weights:**
| Agent | Raw Logistic Coef | Suggested Normalized Weight |
|---|---|---|
| **visual** | +0.0497 | **0.0297** (3.0%) |
| **temporal** | +0.5571 | **0.3328** (33.3%) |
| **frequency** | +0.0703 | **0.0420** (4.2%) |
| **audio** | +0.3614 | **0.2159** (21.6%) |
| **universal** | +0.6353 | **0.3796** (38.0%) |

> [!NOTE]
> These weights are indicative diagnostic suggestions derived from the evaluation dataset. System configurations (`config.yaml`) were not modified.

## 8. Runtime & Latency Performance

| Source | N | Mean Time (s) | Median Time (s) | Min Time (s) | Max Time (s) |
|---|---|---|---|---|---|
| sdfvd | 42 | 16.38s | 14.20s | 5.09s | 50.52s |
| synthforensics | 60 | 16.21s | 10.23s | 4.94s | 62.13s |

## 9. Confound Analysis & Within-Source Benchmark

### Video Encoding & Format Profile Across Datasets
| Source | Label | Videos | Codec(s) | Mean Res | FPS Range | Audio Available | Mean Duration |
|---|---|---|---|---|---|---|---|
| sdfvd | fake | 21 | mp4 | ~1280x720 | 30.0–30.0 | 0/21 (0%) | 3.31s |
| synthforensics | fake | 60 | mp4 | ~720x480 | 8.0–25.0 | 16/60 (27%) | 4.79s |
| sdfvd | real | 21 | mp4 | ~1280x720 | 30.0–30.0 | 0/21 (0%) | 3.30s |

### Clean Within-Source Benchmark: SDFVD Only (Real vs Fake)
* **SDFVD Dataset Total Videos:** 42 (53 Real, 53 Fake)
* **Format Parity:** Both Real and Fake in SDFVD share the identical MPEG-4 codec, 30.0 FPS, matched resolutions, and zero audio.
* **Within-Source ROC-AUC:** **`0.6190`**
* **Best Decision Threshold:** `0.1805`
* **Within-Source Accuracy:** `61.9%` (TPR: `81.0%`, FPR: `57.1%`)

**Per-Agent AUC within SDFVD:**
| Agent | Real N | Fake N | Real Mean | Fake Mean | SDFVD AUC |
|---|---|---|---|---|---|
| **visual** | 21 | 21 | 0.4946 | 0.4953 | **0.5556** |
| **temporal** | 21 | 21 | 0.4048 | 0.4109 | **0.4943** |
| **frequency** | 21 | 21 | 0.1164 | 0.1382 | **0.6293** |
| **audio** | 21 | 21 | 0.5000 | 0.5000 | **0.5000** |
| **universal** | 21 | 21 | 0.1270 | 0.1283 | **0.5941** |