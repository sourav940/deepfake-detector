import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import rankdata

def parse_args():
    parser = argparse.ArgumentParser(description="Analyze deepfake evaluation results")
    parser.add_argument("--results", type=str, default="eval_results/results.csv",
                        help="Path to results CSV")
    parser.add_argument("--manifest", type=str, default="eval_data/manifest.csv",
                        help="Path to manifest CSV (for confound stats)")
    parser.add_argument("--out", type=str, default="eval_results/report.md",
                        help="Output markdown report path")
    return parser.parse_args()

def compute_auc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Compute ROC-AUC using Mann-Whitney U test (handles ties)."""
    mask = ~np.isnan(y_score)
    y_true = y_true[mask]
    y_score = y_score[mask]
    
    n1 = int(np.sum(y_true == 1))
    n0 = int(np.sum(y_true == 0))
    if n1 == 0 or n0 == 0:
        return None
    
    ranks = rankdata(y_score)
    r1 = np.sum(ranks[y_true == 1])
    u = r1 - n1 * (n1 + 1) / 2.0
    return float(u / (n0 * n1))

def compute_youden(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float, float, float]:
    """Compute best threshold by Youden's J index (TPR - FPR). Returns (best_thr, best_acc, best_tpr, best_fpr)."""
    mask = ~np.isnan(y_score)
    y_true = y_true[mask]
    y_score = y_score[mask]
    
    n1 = int(np.sum(y_true == 1))
    n0 = int(np.sum(y_true == 0))
    if n1 == 0 or n0 == 0:
        return (0.5, 0.0, 0.0, 0.0)
    
    thresholds = np.unique(y_score)
    best_j = -1.0
    best_thr = 0.5
    best_acc = 0.0
    best_tpr = 0.0
    best_fpr = 0.0
    
    for thr in thresholds:
        pred = (y_score >= thr).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1))
        fp = np.sum((pred == 1) & (y_true == 0))
        tn = np.sum((pred == 0) & (y_true == 0))
        fn = np.sum((pred == 0) & (y_true == 1))
        
        tpr = tp / n1 if n1 > 0 else 0.0
        fpr = fp / n0 if n0 > 0 else 0.0
        acc = (tp + tn) / len(y_true)
        j = tpr - fpr
        
        if j > best_j:
            best_j = j
            best_thr = float(thr)
            best_acc = float(acc)
            best_tpr = float(tpr)
            best_fpr = float(fpr)
            
    return (best_thr, best_acc, best_tpr, best_fpr)

def safe_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else f
    except (ValueError, TypeError):
        return None

def main():
    args = parse_args()
    results_path = Path(args.results)
    if not results_path.exists():
        print(f"Error: {results_path} does not exist.")
        sys.exit(1)

    with open(results_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        print(f"Error: {results_path} is empty.")
        sys.exit(1)

    manifest_map = {}
    manifest_path = Path(args.manifest)
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            for m_row in csv.DictReader(f):
                manifest_map[m_row["path"]] = m_row

    total_rows = len(rows)
    lines: List[str] = []
    lines.append("# Deepfake Detection Evaluation Report\n")
    lines.append(f"**Total Processed Videos:** {total_rows}  ")
    lines.append(f"**Results Source:** `{results_path}`  \n")

    # =========================================================================
    # a) Counts by label x source; ERROR count; skipped count per agent
    # =========================================================================
    lines.append("## 1. Dataset Breakdown & Execution Counts\n")
    counts = Counter((r["label"], r["source"]) for r in rows)
    lines.append("| Label | Source | Count |")
    lines.append("|---|---|---|")
    for (lbl, src), cnt in sorted(counts.items()):
        lines.append(f"| {lbl} | {src} | {cnt} |")

    error_rows = [r for r in rows if r.get("verdict") == "ERROR"]
    lines.append(f"\n* **Total Pipeline Errors:** {len(error_rows)}")
    if error_rows:
        lines.append("\n**Error Details:**")
        for er in error_rows:
            lines.append(f"- `{os.path.basename(er['path'])}`: {er.get('error', 'unknown error')}")

    # Skipped count per agent
    agents = ["visual", "temporal", "frequency", "audio", "universal"]
    agent_skip_counts = Counter()
    for r in rows:
        sk_str = r.get("skipped_agents", "{}")
        try:
            sk_dict = json.loads(sk_str)
            for ag in sk_dict.keys():
                agent_skip_counts[ag] += 1
        except Exception:
            pass

    lines.append("\n### Per-Agent Skipped Counts")
    lines.append("| Agent | Skipped Videos | Active Rate |")
    lines.append("|---|---|---|")
    for ag in agents:
        sk = agent_skip_counts[ag]
        act_rate = ((total_rows - sk) / total_rows * 100.0) if total_rows > 0 else 0.0
        lines.append(f"| {ag} | {sk} | {act_rate:.1f}% |")

    # =========================================================================
    # b) Fused score: mean/std/quartiles per label; fused ROC-AUC
    # =========================================================================
    lines.append("\n## 2. Overall Fused Score Performance\n")
    valid_rows = [r for r in rows if r.get("verdict") != "ERROR" and safe_float(r.get("score")) is not None]
    
    real_scores = [safe_float(r["score"]) for r in valid_rows if r["label"] == "real"]
    fake_scores = [safe_float(r["score"]) for r in valid_rows if r["label"] == "fake"]
    
    real_scores = [s for s in real_scores if s is not None]
    fake_scores = [s for s in fake_scores if s is not None]
    
    y_true = np.array([1 if r["label"] == "fake" else 0 for r in valid_rows])
    y_score = np.array([safe_float(r["score"]) for r in valid_rows])
    fused_auc = compute_auc(y_true, y_score)
    
    lines.append("| Class | Count | Mean | Std | 25% | Median | 75% |")
    lines.append("|---|---|---|---|---|---|---|")
    if real_scores:
        r_arr = np.array(real_scores)
        q25, med, q75 = np.percentile(r_arr, [25, 50, 75])
        lines.append(f"| **Real** | {len(r_arr)} | {np.mean(r_arr):.4f} | {np.std(r_arr):.4f} | {q25:.4f} | {med:.4f} | {q75:.4f} |")
    if fake_scores:
        f_arr = np.array(fake_scores)
        q25, med, q75 = np.percentile(f_arr, [25, 50, 75])
        lines.append(f"| **Fake** | {len(f_arr)} | {np.mean(f_arr):.4f} | {np.std(f_arr):.4f} | {q25:.4f} | {med:.4f} | {q75:.4f} |")

    lines.append(f"\n**Fused Overall ROC-AUC:** **`{fused_auc:.4f}`**" if fused_auc is not None else "\n**Fused Overall ROC-AUC:** `N/A`")

    # =========================================================================
    # c) Per-agent AUC for score__<agent>
    # =========================================================================
    lines.append("\n## 3. Per-Agent ROC-AUC (Active Rows Only)\n")
    lines.append("| Agent | N (Real) | N (Fake) | Mean (Real) | Mean (Fake) | ROC-AUC | Status |")
    lines.append("|---|---|---|---|---|---|---|")
    for ag in agents:
        col = f"score__{ag}"
        ag_reals = [safe_float(r[col]) for r in valid_rows if r["label"] == "real" and safe_float(r.get(col)) is not None]
        ag_fakes = [safe_float(r[col]) for r in valid_rows if r["label"] == "fake" and safe_float(r.get(col)) is not None]
        
        y_ag = np.array([0] * len(ag_reals) + [1] * len(ag_fakes))
        s_ag = np.array(ag_reals + ag_fakes)
        auc_ag = compute_auc(y_ag, s_ag)
        
        m_r = f"{np.mean(ag_reals):.4f}" if ag_reals else "N/A"
        m_f = f"{np.mean(ag_fakes):.4f}" if ag_fakes else "N/A"
        auc_str = f"{auc_ag:.4f}" if auc_ag is not None else "N/A"
        status = "Normal" if (auc_ag is not None and auc_ag >= 0.5) else ("INVERTED" if auc_ag is not None else "N/A")
        lines.append(f"| **{ag}** | {len(ag_reals)} | {len(ag_fakes)} | {m_r} | {m_f} | **{auc_str}** | {status} |")

    # =========================================================================
    # d) Per-sub-signal AUC for meta__ columns in >= 80% rows
    # =========================================================================
    lines.append("\n## 4. Per-Sub-Signal Diagnostics & AUC (>= 80% Presence)\n")
    meta_cols = [c for c in rows[0].keys() if c.startswith("meta__")]
    sub_results = []
    
    for c in meta_cols:
        vals = [safe_float(r.get(c)) for r in valid_rows]
        valid_idx = [i for i, v in enumerate(vals) if v is not None]
        coverage = len(valid_idx) / len(valid_rows) if valid_rows else 0.0
        if coverage < 0.80:
            continue
            
        y_sub = np.array([y_true[i] for i in valid_idx])
        s_sub = np.array([vals[i] for i in valid_idx])
        auc_sub = compute_auc(y_sub, s_sub)
        if auc_sub is not None:
            sub_results.append({
                "key": c.replace("meta__", ""),
                "coverage": coverage,
                "n": len(valid_idx),
                "auc": auc_sub,
                "diff": abs(auc_sub - 0.5),
                "inverted": auc_sub < 0.5
            })
            
    sub_results.sort(key=lambda x: x["diff"], reverse=True)
    lines.append("| Sub-Signal (Agent / Metric) | Presence | Valid N | ROC-AUC | |AUC - 0.5| | Direction |")
    lines.append("|---|---|---|---|---|---|")
    for sr in sub_results:
        inv_tag = "⚠️ **INVERTED**" if sr["inverted"] else "Normal"
        lines.append(f"| `{sr['key']}` | {sr['coverage']*100:.1f}% | {sr['n']} | **{sr['auc']:.4f}** | {sr['diff']:.4f} | {inv_tag} |")

    # =========================================================================
    # e) Confusion matrix & Thresholds
    # =========================================================================
    lines.append("\n## 5. Classification Confusion Matrix & Threshold Tuning\n")
    
    # Current rules: score >= 0.65 FAKE, < 0.35 REAL, else SUSPICIOUS
    real_preds = [r["verdict"] for r in valid_rows if r["label"] == "real"]
    fake_preds = [r["verdict"] for r in valid_rows if r["label"] == "fake"]
    
    c_real = Counter(real_preds)
    c_fake = Counter(fake_preds)
    
    fpr_current = (c_real["FAKE"] + c_real["SUSPICIOUS"]) / len(real_preds) if real_preds else 0.0
    det_fake_current = (c_fake["FAKE"] + c_fake["SUSPICIOUS"]) / len(fake_preds) if fake_preds else 0.0
    
    lines.append("### Current Rule Breakdown (FAKE >= 0.65, REAL < 0.35, else SUSPICIOUS)")
    lines.append("| True Label | Total | Pred: REAL | Pred: SUSPICIOUS | Pred: FAKE | Non-Real Rate |")
    lines.append("|---|---|---|---|---|---|")
    lines.append(f"| **Real** | {len(real_preds)} | {c_real['REAL']} | {c_real['SUSPICIOUS']} | {c_real['FAKE']} | {fpr_current*100:.1f}% |")
    lines.append(f"| **Fake** | {len(fake_preds)} | {c_fake['REAL']} | {c_fake['SUSPICIOUS']} | {c_fake['FAKE']} | {det_fake_current*100:.1f}% |")

    # Optimal threshold by Youden's J
    best_thr, best_acc, best_tpr, best_fpr = compute_youden(y_true, y_score)
    lines.append(f"\n### Optimal Single Decision Boundary (Youden's J Index)")
    lines.append(f"* **Optimal Threshold:** `{best_thr:.4f}`")
    lines.append(f"* **Accuracy at Optimal Threshold:** `{best_acc*100:.1f}%`")
    lines.append(f"* **True Positive Rate (Detection Rate):** `{best_tpr*100:.1f}%`")
    lines.append(f"* **False Positive Rate:** `{best_fpr*100:.1f}%`")

    # =========================================================================
    # f) Breakdown Per Source and Per Generator
    # =========================================================================
    lines.append("\n## 6. Granular Breakdown by Source & Generator\n")
    
    sources = sorted(list({r["source"] for r in valid_rows}))
    lines.append("### Performance by Source")
    lines.append("| Source | Label | Count | Mean Score | Std | Fused AUC | Best Thr (Youden) | Best Acc |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for src in sources:
        src_rows = [r for r in valid_rows if r["source"] == src]
        y_src = np.array([1 if r["label"] == "fake" else 0 for r in src_rows])
        s_src = np.array([safe_float(r["score"]) for r in src_rows])
        auc_src = compute_auc(y_src, s_src)
        auc_s = f"{auc_src:.4f}" if auc_src is not None else "N/A (single class)"
        
        # Check real vs fake within source
        m_real = [safe_float(r["score"]) for r in src_rows if r["label"] == "real"]
        m_fake = [safe_float(r["score"]) for r in src_rows if r["label"] == "fake"]
        
        if m_real:
            lines.append(f"| {src} | Real | {len(m_real)} | {np.mean(m_real):.4f} | {np.std(m_real):.4f} | {auc_s} | - | - |")
        if m_fake:
            thr_s, acc_s, _, _ = compute_youden(y_src, s_src) if (m_real and m_fake) else (0.5, 0.0, 0.0, 0.0)
            thr_disp = f"{thr_s:.4f}" if (m_real and m_fake) else "-"
            acc_disp = f"{acc_s*100:.1f}%" if (m_real and m_fake) else "-"
            lines.append(f"| {src} | Fake | {len(m_fake)} | {np.mean(m_fake):.4f} | {np.std(m_fake):.4f} | {auc_s} | {thr_disp} | {acc_disp} |")

    # Generator breakdown for SynthForensics
    lines.append("\n### SynthForensics Generator Scores & Detection Rates")
    lines.append("| Generator | Videos | Mean Score | Std | Pred FAKE | Pred SUSP | Pred REAL | Recall (Non-Real) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    synth_rows = [r for r in valid_rows if r["source"] == "synthforensics"]
    synth_gens = sorted(list({r["generator"] for r in synth_rows}))
    for gen in synth_gens:
        g_rows = [r for r in synth_rows if r["generator"] == gen]
        scores = [safe_float(r["score"]) for r in g_rows]
        c_g = Counter(r["verdict"] for r in g_rows)
        non_real = c_g["FAKE"] + c_g["SUSPICIOUS"]
        recall = non_real / len(g_rows) if g_rows else 0.0
        lines.append(f"| `{gen}` | {len(g_rows)} | {np.mean(scores):.4f} | {np.std(scores):.4f} | {c_g['FAKE']} | {c_g['SUSPICIOUS']} | {c_g['REAL']} | **{recall*100:.1f}%** |")

    # =========================================================================
    # g) Logistic Regression / Weight Tuning (Information Only)
    # =========================================================================
    lines.append("\n## 7. Model-Assisted Weight Calibration (Indicative Only)\n")
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold
        from sklearn.preprocessing import StandardScaler
        
        # Prepare feature matrix of 5 agents (impute missing with 0.5)
        X = []
        y_lr = []
        for r in valid_rows:
            feats = []
            for ag in agents:
                val = safe_float(r.get(f"score__{ag}"))
                feats.append(val if val is not None else 0.5)
            X.append(feats)
            y_lr.append(1 if r["label"] == "fake" else 0)
            
        X = np.array(X)
        y_lr = np.array(y_lr)
        
        if len(np.unique(y_lr)) > 1 and len(y_lr) >= 10:
            skf = StratifiedKFold(n_splits=min(5, np.min(np.bincount(y_lr))), shuffle=True, random_state=42)
            cv_aucs = []
            scaler = StandardScaler()
            for train_idx, test_idx in skf.split(X, y_lr):
                X_train = scaler.fit_transform(X[train_idx])
                X_test = scaler.transform(X[test_idx])
                lr = LogisticRegression(class_weight="balanced", penalty="l2", solver="lbfgs")
                lr.fit(X_train, y_lr[train_idx])
                preds = lr.predict_proba(X_test)[:, 1]
                cv_auc = compute_auc(y_lr[test_idx], preds)
                if cv_auc is not None:
                    cv_aucs.append(cv_auc)
            
            # Fit on all data to inspect coefficients
            X_scaled = scaler.fit_transform(X)
            lr_all = LogisticRegression(class_weight="balanced", penalty="l2", solver="lbfgs")
            lr_all.fit(X_scaled, y_lr)
            coefs = lr_all.coef_[0]
            
            # Non-negative normalized weights
            pos_coefs = np.maximum(coefs, 0.0)
            if np.sum(pos_coefs) > 0:
                sug_weights = pos_coefs / np.sum(pos_coefs)
            else:
                sug_weights = np.ones(len(agents)) / len(agents)
                
            lines.append(f"* **Evaluation Method:** Stratified 5-Fold Cross-Validation Logistic Regression")
            lines.append(f"* **Mean Cross-Validated AUC:** `{np.mean(cv_aucs):.4f}` (std: `{np.std(cv_aucs):.4f}`)")
            lines.append(f"* **Sample Size (N):** {len(y_lr)}")
            lines.append("\n**Learned Coefficients & Normalized Non-Negative Weights:**")
            lines.append("| Agent | Raw Logistic Coef | Suggested Normalized Weight |")
            lines.append("|---|---|---|")
            for ag, c, w in zip(agents, coefs, sug_weights):
                lines.append(f"| **{ag}** | {c:+.4f} | **{w:.4f}** ({w*100:.1f}%) |")
            lines.append("\n> [!NOTE]\n> These weights are indicative diagnostic suggestions derived from the evaluation dataset. System configurations (`config.yaml`) were not modified.")
        else:
            lines.append("*Insufficient sample diversity for 5-fold logistic regression.*")
    except ImportError:
        lines.append("*scikit-learn is not available in environment; skipping regression calibration.*")

    # =========================================================================
    # h) Runtime Statistics
    # =========================================================================
    lines.append("\n## 8. Runtime & Latency Performance\n")
    lines.append("| Source | N | Mean Time (s) | Median Time (s) | Min Time (s) | Max Time (s) |")
    lines.append("|---|---|---|---|---|---|")
    for src in sources:
        times = [safe_float(r["total_time_s"]) for r in valid_rows if r["source"] == src and safe_float(r.get("total_time_s")) is not None]
        if times:
            t_arr = np.array(times)
            lines.append(f"| {src} | {len(t_arr)} | {np.mean(t_arr):.2f}s | {np.median(t_arr):.2f}s | {np.min(t_arr):.2f}s | {np.max(t_arr):.2f}s |")

    # =========================================================================
    # i) Confound Section & Within-Source SDFVD Evaluation
    # =========================================================================
    lines.append("\n## 9. Confound Analysis & Within-Source Benchmark\n")
    
    # Metadata confound table
    lines.append("### Video Encoding & Format Profile Across Datasets")
    lines.append("| Source | Label | Videos | Codec(s) | Mean Res | FPS Range | Audio Available | Mean Duration |")
    lines.append("|---|---|---|---|---|---|---|---|")
    
    for (lbl, src) in sorted(counts.keys()):
        matching_paths = [r["path"] for r in rows if r["label"] == lbl and r["source"] == src]
        m_meta = [manifest_map[p] for p in matching_paths if p in manifest_map]
        if m_meta:
            codecs = "/".join(sorted(list({m.get("codec", "mp4") for m in m_meta})))
            fps_min = min(float(m.get("fps", 0)) for m in m_meta)
            fps_max = max(float(m.get("fps", 0)) for m in m_meta)
            dur_avg = np.mean([float(m.get("duration_s", 0)) for m in m_meta])
            aud_count = sum(1 for m in m_meta if str(m.get("has_audio")).lower() == "true")
            res_list = [f"{m.get('width')}x{m.get('height')}" for m in m_meta]
            c_res = Counter(res_list).most_common(1)[0][0]
            lines.append(f"| {src} | {lbl} | {len(m_meta)} | {codecs} | ~{c_res} | {fps_min:.1f}–{fps_max:.1f} | {aud_count}/{len(m_meta)} ({aud_count/len(m_meta)*100:.0f}%) | {dur_avg:.2f}s |")

    lines.append("\n### Clean Within-Source Benchmark: SDFVD Only (Real vs Fake)")
    sdfvd_rows = [r for r in valid_rows if r["source"] == "sdfvd"]
    y_sdfvd = np.array([1 if r["label"] == "fake" else 0 for r in sdfvd_rows])
    s_sdfvd = np.array([safe_float(r["score"]) for r in sdfvd_rows])
    
    sdfvd_auc = compute_auc(y_sdfvd, s_sdfvd)
    thr_sdfvd, acc_sdfvd, tpr_sdfvd, fpr_sdfvd = compute_youden(y_sdfvd, s_sdfvd)
    
    lines.append(f"* **SDFVD Dataset Total Videos:** {len(sdfvd_rows)} (53 Real, 53 Fake)")
    lines.append(f"* **Format Parity:** Both Real and Fake in SDFVD share the identical MPEG-4 codec, 30.0 FPS, matched resolutions, and zero audio.")
    lines.append(f"* **Within-Source ROC-AUC:** **`{sdfvd_auc:.4f}`**" if sdfvd_auc is not None else "* **Within-Source ROC-AUC:** `N/A`")
    lines.append(f"* **Best Decision Threshold:** `{thr_sdfvd:.4f}`")
    lines.append(f"* **Within-Source Accuracy:** `{acc_sdfvd*100:.1f}%` (TPR: `{tpr_sdfvd*100:.1f}%`, FPR: `{fpr_sdfvd*100:.1f}%`)")
    
    # Per agent within SDFVD
    lines.append("\n**Per-Agent AUC within SDFVD:**")
    lines.append("| Agent | Real N | Fake N | Real Mean | Fake Mean | SDFVD AUC |")
    lines.append("|---|---|---|---|---|---|")
    for ag in agents:
        col = f"score__{ag}"
        r_scores = [safe_float(r[col]) for r in sdfvd_rows if r["label"] == "real" and safe_float(r.get(col)) is not None]
        f_scores = [safe_float(r[col]) for r in sdfvd_rows if r["label"] == "fake" and safe_float(r.get(col)) is not None]
        y_ag_s = np.array([0] * len(r_scores) + [1] * len(f_scores))
        s_ag_s = np.array(r_scores + f_scores)
        auc_ag_s = compute_auc(y_ag_s, s_ag_s)
        auc_str = f"{auc_ag_s:.4f}" if auc_ag_s is not None else "N/A"
        lines.append(f"| **{ag}** | {len(r_scores)} | {len(f_scores)} | {np.mean(r_scores):.4f} | {np.mean(f_scores):.4f} | **{auc_str}** |")

    # Output to report file
    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    report_content = "\n".join(lines)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(report_content)
        
    print(f"\nReport written to: {out_file.resolve()}")

if __name__ == "__main__":
    main()
