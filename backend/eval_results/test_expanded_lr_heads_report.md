# Deepfake Detection Evaluation Report

**Total Processed Videos:** 102  
**Results Source:** `eval_results\test_expanded_lr_heads_results.csv`  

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
| **Real** | 21 | 0.2523 | 0.0763 | 0.1980 | 0.2334 | 0.2693 |
| **Fake** | 81 | 0.2890 | 0.0789 | 0.2204 | 0.2923 | 0.3440 |

**Fused Overall ROC-AUC:** **`0.6396`**

## 3. Per-Agent ROC-AUC (Active Rows Only)

| Agent | N (Real) | N (Fake) | Mean (Real) | Mean (Fake) | ROC-AUC | Status |
|---|---|---|---|---|---|---|
| **visual** | 21 | 81 | 0.5031 | 0.4985 | **0.4797** | INVERTED |
| **temporal** | 21 | 81 | 0.4048 | 0.5343 | **0.6508** | Normal |
| **frequency** | 21 | 81 | 0.1164 | 0.1248 | **0.5397** | Normal |
| **audio** | 21 | 81 | 0.5000 | 0.5082 | **0.5185** | Normal |
| **universal** | 21 | 81 | 0.3754 | 0.4513 | **0.6684** | Normal |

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
| **Real** | 21 | 11 | 5 | 5 | 47.6% |
| **Fake** | 81 | 25 | 18 | 38 | 69.1% |

### Optimal Single Decision Boundary (Youden's J Index)
* **Optimal Threshold:** `0.2750`
* **Accuracy at Optimal Threshold:** `58.8%`
* **True Positive Rate (Detection Rate):** `54.3%`
* **False Positive Rate:** `23.8%`

## 6. Granular Breakdown by Source & Generator

### Performance by Source
| Source | Label | Count | Mean Score | Std | Fused AUC | Best Thr (Youden) | Best Acc |
|---|---|---|---|---|---|---|---|
| sdfvd | Real | 21 | 0.2523 | 0.0763 | 0.6168 | - | - |
| sdfvd | Fake | 21 | 0.2847 | 0.0829 | 0.6168 | 0.2923 | 61.9% |
| synthforensics | Fake | 60 | 0.2905 | 0.0775 | N/A (single class) | - | - |

### SynthForensics Generator Scores & Detection Rates
| Generator | Videos | Mean Score | Std | Pred FAKE | Pred SUSP | Pred REAL | Recall (Non-Real) |
|---|---|---|---|---|---|---|---|
| `cogvideox` | 8 | 0.2667 | 0.0636 | 3 | 1 | 4 | **50.0%** |
| `daVinci-MagiHuman` | 8 | 0.3017 | 0.0799 | 4 | 2 | 2 | **75.0%** |
| `helios` | 8 | 0.3330 | 0.0925 | 5 | 2 | 1 | **87.5%** |
| `ltx_2-3` | 8 | 0.3156 | 0.0828 | 5 | 2 | 1 | **87.5%** |
| `magi-1` | 8 | 0.2745 | 0.0486 | 4 | 2 | 2 | **75.0%** |
| `self-forcing` | 4 | 0.2770 | 0.0568 | 1 | 2 | 1 | **75.0%** |
| `skyreels-v2` | 8 | 0.2722 | 0.0713 | 4 | 1 | 3 | **62.5%** |
| `wan2-1` | 8 | 0.2765 | 0.0780 | 4 | 1 | 3 | **62.5%** |

## 7. Model-Assisted Weight Calibration (Indicative Only)

* **Evaluation Method:** Stratified 5-Fold Cross-Validation Logistic Regression
* **Mean Cross-Validated AUC:** `0.6535` (std: `0.1173`)
* **Sample Size (N):** 102

**Learned Coefficients & Normalized Non-Negative Weights:**
| Agent | Raw Logistic Coef | Suggested Normalized Weight |
|---|---|---|
| **visual** | -0.0204 | **0.0000** (0.0%) |
| **temporal** | +0.6438 | **0.3030** (30.3%) |
| **frequency** | +0.2216 | **0.1043** (10.4%) |
| **audio** | +0.5640 | **0.2655** (26.6%) |
| **universal** | +0.6949 | **0.3271** (32.7%) |

> [!NOTE]
> These weights are indicative diagnostic suggestions derived from the evaluation dataset. System configurations (`config.yaml`) were not modified.

## 8. Runtime & Latency Performance

| Source | N | Mean Time (s) | Median Time (s) | Min Time (s) | Max Time (s) |
|---|---|---|---|---|---|
| sdfvd | 42 | 11.34s | 12.37s | 4.62s | 22.22s |
| synthforensics | 60 | 12.59s | 7.59s | 4.61s | 36.98s |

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
* **Within-Source ROC-AUC:** **`0.6168`**
* **Best Decision Threshold:** `0.2923`
* **Within-Source Accuracy:** `61.9%` (TPR: `47.6%`, FPR: `23.8%`)

**Per-Agent AUC within SDFVD:**
| Agent | Real N | Fake N | Real Mean | Fake Mean | SDFVD AUC |
|---|---|---|---|---|---|
| **visual** | 21 | 21 | 0.5031 | 0.5130 | **0.4966** |
| **temporal** | 21 | 21 | 0.4048 | 0.4109 | **0.4943** |
| **frequency** | 21 | 21 | 0.1164 | 0.1382 | **0.6293** |
| **audio** | 21 | 21 | 0.5000 | 0.5000 | **0.5000** |
| **universal** | 21 | 21 | 0.3754 | 0.3818 | **0.5351** |