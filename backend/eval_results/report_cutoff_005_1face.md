# Deepfake Detection Evaluation Report

**Total Processed Videos:** 154  
**Results Source:** `eval_results\results_cutoff_005_1face.csv`  

## 1. Dataset Breakdown & Execution Counts

| Label | Source | Count |
|---|---|---|
| fake | sdfvd | 53 |
| fake | synthforensics | 48 |
| real | sdfvd | 53 |

* **Total Pipeline Errors:** 0

### Per-Agent Skipped Counts
| Agent | Skipped Videos | Active Rate |
|---|---|---|
| visual | 69 | 55.2% |
| temporal | 98 | 36.4% |
| frequency | 0 | 100.0% |
| audio | 145 | 5.8% |
| universal | 0 | 100.0% |

## 2. Overall Fused Score Performance

| Class | Count | Mean | Std | 25% | Median | 75% |
|---|---|---|---|---|---|---|
| **Real** | 53 | 0.1779 | 0.0684 | 0.1200 | 0.1733 | 0.2171 |
| **Fake** | 101 | 0.2126 | 0.0910 | 0.1270 | 0.1867 | 0.2923 |

**Fused Overall ROC-AUC:** **`0.6026`**

## 3. Per-Agent ROC-AUC (Active Rows Only)

| Agent | N (Real) | N (Fake) | Mean (Real) | Mean (Fake) | ROC-AUC | Status |
|---|---|---|---|---|---|---|
| **visual** | 53 | 101 | 0.5011 | 0.5000 | **0.4812** | INVERTED |
| **temporal** | 53 | 101 | 0.3821 | 0.3895 | **0.5119** | Normal |
| **frequency** | 53 | 101 | 0.0988 | 0.1274 | **0.6613** | Normal |
| **audio** | 53 | 101 | 0.5000 | 0.5223 | **0.5446** | Normal |
| **universal** | 53 | 101 | 0.1304 | 0.1331 | **0.5697** | Normal |

## 4. Per-Sub-Signal Diagnostics & AUC (>= 80% Presence)

| Sub-Signal (Agent / Metric) | Presence | Valid N | ROC-AUC | |AUC - 0.5| | Direction |
|---|---|---|---|---|---|
| `universal__fft_score` | 100.0% | 154 | **0.6930** | 0.1930 | Normal |
| `frequency__dct_score` | 100.0% | 154 | **0.6583** | 0.1583 | Normal |
| `frequency__dct_mean` | 100.0% | 154 | **0.6583** | 0.1583 | Normal |
| `frequency__cross_channel_score` | 100.0% | 154 | **0.6545** | 0.1545 | Normal |
| `frequency__corr_mean` | 100.0% | 154 | **0.6545** | 0.1545 | Normal |
| `frequency__dct_ratio_mean` | 100.0% | 154 | **0.6540** | 0.1540 | Normal |
| `frequency__mean_pearson_rgb` | 100.0% | 154 | **0.6484** | 0.1484 | Normal |
| `universal__cnn_logit_min` | 100.0% | 154 | **0.5853** | 0.0853 | Normal |
| `frequency__dct_mid_ratio` | 100.0% | 154 | **0.5767** | 0.0767 | Normal |
| `frequency__dct_high_ratio` | 100.0% | 154 | **0.4438** | 0.0562 | ⚠️ **INVERTED** |
| `universal__cnn_logit_mean` | 100.0% | 154 | **0.5481** | 0.0481 | Normal |
| `universal__clip_score` | 100.0% | 154 | **0.5401** | 0.0401 | Normal |
| `frequency__n_frames_used` | 100.0% | 154 | **0.5361** | 0.0361 | Normal |
| `frequency__n_crops` | 100.0% | 154 | **0.5361** | 0.0361 | Normal |
| `frequency__valid_crops` | 100.0% | 154 | **0.5361** | 0.0361 | Normal |
| `universal__n_frames` | 100.0% | 154 | **0.5361** | 0.0361 | Normal |
| `universal__cnn_n_crops` | 100.0% | 154 | **0.5361** | 0.0361 | Normal |
| `universal__cnn_score` | 100.0% | 154 | **0.4921** | 0.0079 | ⚠️ **INVERTED** |
| `universal__cnn_prob_mean` | 100.0% | 154 | **0.4921** | 0.0079 | ⚠️ **INVERTED** |
| `universal__cnn_logit_max` | 100.0% | 154 | **0.4965** | 0.0035 | ⚠️ **INVERTED** |
| `frequency__fft_score` | 100.0% | 154 | **0.5003** | 0.0003 | Normal |
| `frequency__spike_mean` | 100.0% | 154 | **0.5003** | 0.0003 | Normal |
| `universal__face_ratio` | 100.0% | 154 | **0.5000** | 0.0000 | Normal |

## 5. Classification Confusion Matrix & Threshold Tuning

### Current Rule Breakdown (FAKE >= 0.65, REAL < 0.35, else SUSPICIOUS)
| True Label | Total | Pred: REAL | Pred: SUSPICIOUS | Pred: FAKE | Non-Real Rate |
|---|---|---|---|---|---|
| **Real** | 53 | 53 | 0 | 0 | 0.0% |
| **Fake** | 101 | 91 | 10 | 0 | 9.9% |

### Optimal Single Decision Boundary (Youden's J Index)
* **Optimal Threshold:** `0.2659`
* **Accuracy at Optimal Threshold:** `56.5%`
* **True Positive Rate (Detection Rate):** `39.6%`
* **False Positive Rate:** `11.3%`

## 6. Granular Breakdown by Source & Generator

### Performance by Source
| Source | Label | Count | Mean Score | Std | Fused AUC | Best Thr (Youden) | Best Acc |
|---|---|---|---|---|---|---|---|
| sdfvd | Real | 53 | 0.1779 | 0.0684 | 0.5602 | - | - |
| sdfvd | Fake | 53 | 0.1942 | 0.0772 | 0.5602 | 0.2659 | 59.4% |
| synthforensics | Fake | 48 | 0.2329 | 0.1002 | N/A (single class) | - | - |

### SynthForensics Generator Scores & Detection Rates
| Generator | Videos | Mean Score | Std | Pred FAKE | Pred SUSP | Pred REAL | Recall (Non-Real) |
|---|---|---|---|---|---|---|---|
| `cogvideox` | 6 | 0.2278 | 0.0908 | 0 | 0 | 6 | **0.0%** |
| `daVinci-MagiHuman` | 6 | 0.3307 | 0.0798 | 0 | 4 | 2 | **66.7%** |
| `helios` | 6 | 0.2132 | 0.0915 | 0 | 0 | 6 | **0.0%** |
| `ltx_2-3` | 6 | 0.2936 | 0.0995 | 0 | 4 | 2 | **66.7%** |
| `magi-1` | 6 | 0.2417 | 0.0855 | 0 | 1 | 5 | **16.7%** |
| `self-forcing` | 6 | 0.1136 | 0.0073 | 0 | 0 | 6 | **0.0%** |
| `skyreels-v2` | 6 | 0.2496 | 0.0603 | 0 | 0 | 6 | **0.0%** |
| `wan2-1` | 6 | 0.1928 | 0.0814 | 0 | 0 | 6 | **0.0%** |

## 7. Model-Assisted Weight Calibration (Indicative Only)

* **Evaluation Method:** Stratified 5-Fold Cross-Validation Logistic Regression
* **Mean Cross-Validated AUC:** `0.6326` (std: `0.0467`)
* **Sample Size (N):** 154

**Learned Coefficients & Normalized Non-Negative Weights:**
| Agent | Raw Logistic Coef | Suggested Normalized Weight |
|---|---|---|
| **visual** | -0.1543 | **0.0000** (0.0%) |
| **temporal** | +0.0427 | **0.0297** (3.0%) |
| **frequency** | +0.5184 | **0.3604** (36.0%) |
| **audio** | +0.8774 | **0.6099** (61.0%) |
| **universal** | -0.1340 | **0.0000** (0.0%) |

> [!NOTE]
> These weights are indicative diagnostic suggestions derived from the evaluation dataset. System configurations (`config.yaml`) were not modified.

## 8. Runtime & Latency Performance

| Source | N | Mean Time (s) | Median Time (s) | Min Time (s) | Max Time (s) |
|---|---|---|---|---|---|
| sdfvd | 106 | 10.76s | 11.62s | 4.61s | 22.00s |
| synthforensics | 48 | 13.30s | 7.73s | 4.63s | 35.60s |

## 9. Confound Analysis & Within-Source Benchmark

### Video Encoding & Format Profile Across Datasets
| Source | Label | Videos | Codec(s) | Mean Res | FPS Range | Audio Available | Mean Duration |
|---|---|---|---|---|---|---|---|
| sdfvd | fake | 53 | mp4 | ~1280x720 | 30.0–30.0 | 0/53 (0%) | 3.37s |
| synthforensics | fake | 48 | mp4 | ~960x544 | 8.0–25.0 | 12/48 (25%) | 4.86s |
| sdfvd | real | 53 | mp4 | ~1280x720 | 30.0–30.0 | 0/53 (0%) | 3.35s |

### Clean Within-Source Benchmark: SDFVD Only (Real vs Fake)
* **SDFVD Dataset Total Videos:** 106 (53 Real, 53 Fake)
* **Format Parity:** Both Real and Fake in SDFVD share the identical MPEG-4 codec, 30.0 FPS, matched resolutions, and zero audio.
* **Within-Source ROC-AUC:** **`0.5602`**
* **Best Decision Threshold:** `0.2659`
* **Within-Source Accuracy:** `59.4%` (TPR: `30.2%`, FPR: `11.3%`)

**Per-Agent AUC within SDFVD:**
| Agent | Real N | Fake N | Real Mean | Fake Mean | SDFVD AUC |
|---|---|---|---|---|---|
| **visual** | 53 | 53 | 0.5011 | 0.4998 | **0.4722** |
| **temporal** | 53 | 53 | 0.3821 | 0.3845 | **0.5057** |
| **frequency** | 53 | 53 | 0.0988 | 0.1233 | **0.6347** |
| **audio** | 53 | 53 | 0.5000 | 0.5000 | **0.5000** |
| **universal** | 53 | 53 | 0.1304 | 0.1326 | **0.5943** |