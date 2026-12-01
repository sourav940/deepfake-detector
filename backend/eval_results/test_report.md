# Deepfake Detection Evaluation Report

**Total Processed Videos:** 47  
**Results Source:** `eval_results\test_results.csv`  

## 1. Dataset Breakdown & Execution Counts

| Label | Source | Count |
|---|---|---|
| fake | sdfvd | 16 |
| fake | synthforensics | 15 |
| real | sdfvd | 16 |

* **Total Pipeline Errors:** 0

### Per-Agent Skipped Counts
| Agent | Skipped Videos | Active Rate |
|---|---|---|
| visual | 17 | 63.8% |
| temporal | 24 | 48.9% |
| frequency | 0 | 100.0% |
| audio | 43 | 8.5% |
| universal | 0 | 100.0% |

## 2. Overall Fused Score Performance

| Class | Count | Mean | Std | 25% | Median | 75% |
|---|---|---|---|---|---|---|
| **Real** | 16 | 0.1848 | 0.0793 | 0.1253 | 0.1562 | 0.2338 |
| **Fake** | 31 | 0.2562 | 0.0957 | 0.1532 | 0.2882 | 0.3228 |

**Fused Overall ROC-AUC:** **`0.7016`**

## 3. Per-Agent ROC-AUC (Active Rows Only)

| Agent | N (Real) | N (Fake) | Mean (Real) | Mean (Fake) | ROC-AUC | Status |
|---|---|---|---|---|---|---|
| **visual** | 16 | 31 | 0.5053 | 0.5010 | **0.3972** | INVERTED |
| **temporal** | 16 | 31 | 0.3747 | 0.3937 | **0.5464** | Normal |
| **frequency** | 16 | 31 | 0.1183 | 0.1420 | **0.6381** | Normal |
| **audio** | 16 | 31 | 0.5000 | 0.5348 | **0.5645** | Normal |
| **universal** | 16 | 31 | 0.1273 | 0.1364 | **0.6129** | Normal |

## 4. Per-Sub-Signal Diagnostics & AUC (>= 80% Presence)

| Sub-Signal (Agent / Metric) | Presence | Valid N | ROC-AUC | |AUC - 0.5| | Direction |
|---|---|---|---|---|---|
| `universal__fft_score` | 100.0% | 47 | **0.6996** | 0.1996 | Normal |
| `frequency__cross_channel_score` | 100.0% | 47 | **0.6522** | 0.1522 | Normal |
| `frequency__corr_mean` | 100.0% | 47 | **0.6522** | 0.1522 | Normal |
| `frequency__mean_pearson_rgb` | 100.0% | 47 | **0.6482** | 0.1482 | Normal |
| `frequency__dct_mid_ratio` | 100.0% | 47 | **0.6381** | 0.1381 | Normal |
| `frequency__dct_score` | 100.0% | 47 | **0.6371** | 0.1371 | Normal |
| `frequency__dct_mean` | 100.0% | 47 | **0.6371** | 0.1371 | Normal |
| `frequency__dct_ratio_mean` | 100.0% | 47 | **0.6351** | 0.1351 | Normal |
| `universal__clip_score` | 100.0% | 47 | **0.6038** | 0.1038 | Normal |
| `universal__cnn_logit_min` | 100.0% | 47 | **0.5968** | 0.0968 | Normal |
| `universal__cnn_logit_mean` | 100.0% | 47 | **0.5948** | 0.0948 | Normal |
| `frequency__n_frames_used` | 100.0% | 47 | **0.5534** | 0.0534 | Normal |
| `frequency__n_crops` | 100.0% | 47 | **0.5534** | 0.0534 | Normal |
| `frequency__valid_crops` | 100.0% | 47 | **0.5534** | 0.0534 | Normal |
| `universal__n_frames` | 100.0% | 47 | **0.5534** | 0.0534 | Normal |
| `universal__cnn_n_crops` | 100.0% | 47 | **0.5534** | 0.0534 | Normal |
| `universal__cnn_score` | 100.0% | 47 | **0.5333** | 0.0333 | Normal |
| `universal__cnn_prob_mean` | 100.0% | 47 | **0.5333** | 0.0333 | Normal |
| `frequency__dct_high_ratio` | 100.0% | 47 | **0.4688** | 0.0312 | ⚠️ **INVERTED** |
| `frequency__fft_score` | 100.0% | 47 | **0.5161** | 0.0161 | Normal |
| `frequency__spike_mean` | 100.0% | 47 | **0.5161** | 0.0161 | Normal |
| `universal__cnn_logit_max` | 100.0% | 47 | **0.5121** | 0.0121 | Normal |
| `universal__face_ratio` | 100.0% | 47 | **0.5000** | 0.0000 | Normal |

## 5. Classification Confusion Matrix & Threshold Tuning

### Current Rule Breakdown (FAKE >= 0.65, REAL < 0.35, else SUSPICIOUS)
| True Label | Total | Pred: REAL | Pred: SUSPICIOUS | Pred: FAKE | Non-Real Rate |
|---|---|---|---|---|---|
| **Real** | 16 | 11 | 1 | 4 | 31.2% |
| **Fake** | 31 | 10 | 2 | 19 | 67.7% |

### Optimal Single Decision Boundary (Youden's J Index)
* **Optimal Threshold:** `0.1904`
* **Accuracy at Optimal Threshold:** `70.2%`
* **True Positive Rate (Detection Rate):** `71.0%`
* **False Positive Rate:** `31.2%`

## 6. Granular Breakdown by Source & Generator

### Performance by Source
| Source | Label | Count | Mean Score | Std | Fused AUC | Best Thr (Youden) | Best Acc |
|---|---|---|---|---|---|---|---|
| sdfvd | Real | 16 | 0.1848 | 0.0793 | 0.5977 | - | - |
| sdfvd | Fake | 16 | 0.2170 | 0.0849 | 0.5977 | 0.2074 | 62.5% |
| synthforensics | Fake | 15 | 0.2981 | 0.0886 | N/A (single class) | - | - |

### SynthForensics Generator Scores & Detection Rates
| Generator | Videos | Mean Score | Std | Pred FAKE | Pred SUSP | Pred REAL | Recall (Non-Real) |
|---|---|---|---|---|---|---|---|
| `cogvideox` | 2 | 0.2220 | 0.1143 | 1 | 0 | 1 | **50.0%** |
| `daVinci-MagiHuman` | 2 | 0.3837 | 0.0257 | 2 | 0 | 0 | **100.0%** |
| `helios` | 2 | 0.3146 | 0.0003 | 2 | 0 | 0 | **100.0%** |
| `ltx_2-3` | 2 | 0.3716 | 0.0055 | 2 | 0 | 0 | **100.0%** |
| `magi-1` | 2 | 0.2873 | 0.0968 | 1 | 0 | 1 | **50.0%** |
| `self-forcing` | 1 | 0.1183 | 0.0000 | 0 | 0 | 1 | **0.0%** |
| `skyreels-v2` | 2 | 0.3130 | 0.0144 | 2 | 0 | 0 | **100.0%** |
| `wan2-1` | 2 | 0.2841 | 0.0088 | 2 | 0 | 0 | **100.0%** |

## 7. Model-Assisted Weight Calibration (Indicative Only)

* **Evaluation Method:** Stratified 5-Fold Cross-Validation Logistic Regression
* **Mean Cross-Validated AUC:** `0.5524` (std: `0.2134`)
* **Sample Size (N):** 47

**Learned Coefficients & Normalized Non-Negative Weights:**
| Agent | Raw Logistic Coef | Suggested Normalized Weight |
|---|---|---|
| **visual** | -0.0974 | **0.0000** (0.0%) |
| **temporal** | +0.2174 | **0.1379** (13.8%) |
| **frequency** | +0.4040 | **0.2562** (25.6%) |
| **audio** | +0.6672 | **0.4231** (42.3%) |
| **universal** | +0.2883 | **0.1828** (18.3%) |

> [!NOTE]
> These weights are indicative diagnostic suggestions derived from the evaluation dataset. System configurations (`config.yaml`) were not modified.

## 8. Runtime & Latency Performance

| Source | N | Mean Time (s) | Median Time (s) | Min Time (s) | Max Time (s) |
|---|---|---|---|---|---|
| sdfvd | 32 | 12.70s | 13.29s | 5.16s | 27.61s |
| synthforensics | 15 | 16.56s | 12.59s | 5.50s | 38.66s |

## 9. Confound Analysis & Within-Source Benchmark

### Video Encoding & Format Profile Across Datasets
| Source | Label | Videos | Codec(s) | Mean Res | FPS Range | Audio Available | Mean Duration |
|---|---|---|---|---|---|---|---|
| sdfvd | fake | 16 | mp4 | ~1280x720 | 30.0–30.0 | 0/16 (0%) | 3.29s |
| synthforensics | fake | 15 | mp4 | ~640x384 | 8.0–25.0 | 4/15 (27%) | 4.85s |
| sdfvd | real | 16 | mp4 | ~1280x720 | 30.0–30.0 | 0/16 (0%) | 3.28s |

### Clean Within-Source Benchmark: SDFVD Only (Real vs Fake)
* **SDFVD Dataset Total Videos:** 32 (53 Real, 53 Fake)
* **Format Parity:** Both Real and Fake in SDFVD share the identical MPEG-4 codec, 30.0 FPS, matched resolutions, and zero audio.
* **Within-Source ROC-AUC:** **`0.5977`**
* **Best Decision Threshold:** `0.2074`
* **Within-Source Accuracy:** `62.5%` (TPR: `56.2%`, FPR: `31.2%`)

**Per-Agent AUC within SDFVD:**
| Agent | Real N | Fake N | Real Mean | Fake Mean | SDFVD AUC |
|---|---|---|---|---|---|
| **visual** | 16 | 16 | 0.5053 | 0.5051 | **0.4883** |
| **temporal** | 16 | 16 | 0.3747 | 0.4022 | **0.5781** |
| **frequency** | 16 | 16 | 0.1183 | 0.1439 | **0.6504** |
| **audio** | 16 | 16 | 0.5000 | 0.5000 | **0.5000** |
| **universal** | 16 | 16 | 0.1273 | 0.1283 | **0.5625** |