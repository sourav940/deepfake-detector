# Deepfake Detection Evaluation Report

**Total Processed Videos:** 102  
**Results Source:** `eval_results\test_expanded_results.csv`  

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
| temporal | 82 | 19.6% |
| frequency | 0 | 100.0% |
| audio | 99 | 2.9% |
| universal | 0 | 100.0% |

## 2. Overall Fused Score Performance

| Class | Count | Mean | Std | 25% | Median | 75% |
|---|---|---|---|---|---|---|
| **Real** | 21 | 0.1670 | 0.0735 | 0.1193 | 0.1432 | 0.1788 |
| **Fake** | 81 | 0.1685 | 0.0753 | 0.1156 | 0.1378 | 0.1772 |

**Fused Overall ROC-AUC:** **`0.4982`**

## 3. Per-Agent ROC-AUC (Active Rows Only)

| Agent | N (Real) | N (Fake) | Mean (Real) | Mean (Fake) | ROC-AUC | Status |
|---|---|---|---|---|---|---|
| **visual** | 21 | 81 | 0.4952 | 0.4978 | **0.5814** | Normal |
| **temporal** | 21 | 81 | 0.4066 | 0.4338 | **0.5573** | Normal |
| **frequency** | 21 | 81 | 0.1164 | 0.1248 | **0.5397** | Normal |
| **audio** | 21 | 81 | 0.5000 | 0.5082 | **0.5185** | Normal |
| **universal** | 21 | 81 | 0.1270 | 0.1306 | **0.5291** | Normal |

## 4. Per-Sub-Signal Diagnostics & AUC (>= 80% Presence)

| Sub-Signal (Agent / Metric) | Presence | Valid N | ROC-AUC | |AUC - 0.5| | Direction |
|---|---|---|---|---|---|
| `frequency__dct_mid_ratio` | 100.0% | 102 | **0.7287** | 0.2287 | Normal |
| `universal__fft_score` | 100.0% | 102 | **0.6570** | 0.1570 | Normal |
| `frequency__mean_pearson_rgb` | 100.0% | 102 | **0.6276** | 0.1276 | Normal |
| `frequency__cross_channel_score` | 100.0% | 102 | **0.6261** | 0.1261 | Normal |
| `frequency__corr_mean` | 100.0% | 102 | **0.6261** | 0.1261 | Normal |
| `frequency__dct_high_ratio` | 100.0% | 102 | **0.6052** | 0.1052 | Normal |
| `universal__cnn_logit_min` | 100.0% | 102 | **0.5967** | 0.0967 | Normal |
| `frequency__n_frames_used` | 100.0% | 102 | **0.5717** | 0.0717 | Normal |
| `frequency__n_crops` | 100.0% | 102 | **0.5717** | 0.0717 | Normal |
| `frequency__valid_crops` | 100.0% | 102 | **0.5717** | 0.0717 | Normal |
| `universal__n_frames` | 100.0% | 102 | **0.5717** | 0.0717 | Normal |
| `universal__cnn_n_crops` | 100.0% | 102 | **0.5717** | 0.0717 | Normal |
| `universal__clip_score` | 100.0% | 102 | **0.4389** | 0.0611 | ⚠️ **INVERTED** |
| `universal__cnn_logit_mean` | 100.0% | 102 | **0.5467** | 0.0467 | Normal |
| `frequency__dct_score` | 100.0% | 102 | **0.5367** | 0.0367 | Normal |
| `frequency__dct_mean` | 100.0% | 102 | **0.5367** | 0.0367 | Normal |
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
| **Real** | 21 | 17 | 1 | 3 | 19.0% |
| **Fake** | 81 | 64 | 8 | 9 | 21.0% |

### Optimal Single Decision Boundary (Youden's J Index)
* **Optimal Threshold:** `0.0937`
* **Accuracy at Optimal Threshold:** `80.4%`
* **True Positive Rate (Detection Rate):** `98.8%`
* **False Positive Rate:** `90.5%`

## 6. Granular Breakdown by Source & Generator

### Performance by Source
| Source | Label | Count | Mean Score | Std | Fused AUC | Best Thr (Youden) | Best Acc |
|---|---|---|---|---|---|---|---|
| sdfvd | Real | 21 | 0.1670 | 0.0735 | 0.5918 | - | - |
| sdfvd | Fake | 21 | 0.1930 | 0.0832 | 0.5918 | 0.1575 | 59.5% |
| synthforensics | Fake | 60 | 0.1599 | 0.0703 | N/A (single class) | - | - |

### SynthForensics Generator Scores & Detection Rates
| Generator | Videos | Mean Score | Std | Pred FAKE | Pred SUSP | Pred REAL | Recall (Non-Real) |
|---|---|---|---|---|---|---|---|
| `cogvideox` | 8 | 0.1401 | 0.0627 | 1 | 0 | 7 | **12.5%** |
| `daVinci-MagiHuman` | 8 | 0.1837 | 0.0906 | 1 | 1 | 6 | **25.0%** |
| `helios` | 8 | 0.1818 | 0.0795 | 1 | 2 | 5 | **37.5%** |
| `ltx_2-3` | 8 | 0.1695 | 0.0800 | 1 | 0 | 7 | **12.5%** |
| `magi-1` | 8 | 0.1571 | 0.0553 | 0 | 1 | 7 | **12.5%** |
| `self-forcing` | 4 | 0.1262 | 0.0272 | 0 | 0 | 4 | **0.0%** |
| `skyreels-v2` | 8 | 0.1643 | 0.0746 | 1 | 1 | 6 | **25.0%** |
| `wan2-1` | 8 | 0.1395 | 0.0267 | 0 | 0 | 8 | **0.0%** |

## 7. Model-Assisted Weight Calibration (Indicative Only)

* **Evaluation Method:** Stratified 5-Fold Cross-Validation Logistic Regression
* **Mean Cross-Validated AUC:** `0.5038` (std: `0.1076`)
* **Sample Size (N):** 102

**Learned Coefficients & Normalized Non-Negative Weights:**
| Agent | Raw Logistic Coef | Suggested Normalized Weight |
|---|---|---|
| **visual** | +0.2563 | **0.1794** (17.9%) |
| **temporal** | +0.0882 | **0.0617** (6.2%) |
| **frequency** | +0.0943 | **0.0660** (6.6%) |
| **audio** | +0.3494 | **0.2446** (24.5%) |
| **universal** | +0.6404 | **0.4483** (44.8%) |

> [!NOTE]
> These weights are indicative diagnostic suggestions derived from the evaluation dataset. System configurations (`config.yaml`) were not modified.

## 8. Runtime & Latency Performance

| Source | N | Mean Time (s) | Median Time (s) | Min Time (s) | Max Time (s) |
|---|---|---|---|---|---|
| sdfvd | 42 | 13.37s | 14.29s | 5.10s | 25.66s |
| synthforensics | 60 | 15.16s | 8.71s | 5.10s | 44.53s |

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
* **Within-Source ROC-AUC:** **`0.5918`**
* **Best Decision Threshold:** `0.1575`
* **Within-Source Accuracy:** `59.5%` (TPR: `52.4%`, FPR: `33.3%`)

**Per-Agent AUC within SDFVD:**
| Agent | Real N | Fake N | Real Mean | Fake Mean | SDFVD AUC |
|---|---|---|---|---|---|
| **visual** | 21 | 21 | 0.4952 | 0.4966 | **0.5760** |
| **temporal** | 21 | 21 | 0.4066 | 0.3959 | **0.4785** |
| **frequency** | 21 | 21 | 0.1164 | 0.1382 | **0.6293** |
| **audio** | 21 | 21 | 0.5000 | 0.5000 | **0.5000** |
| **universal** | 21 | 21 | 0.1270 | 0.1283 | **0.5941** |