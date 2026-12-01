import csv
import json
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from scipy.stats import rankdata

# 1. Load split_assignment and STRICTLY filter to tune-set ONLY
split_df = pd.read_csv("eval_data/split_assignment.csv")
tune_df = split_df[split_df["split"] == "tune"].copy()
tune_paths = set(tune_df["filepath"].tolist())
assert len(tune_paths) == 107, f"Expected 107 tune videos, got {len(tune_paths)}"
print(f"Loaded tune-set strictly: {len(tune_paths)} videos (test-set completely excluded).")

# Assign group IDs for CV folding (same grouping rule: SDFVD pairs stay together, SF scene IDs stay together)
def get_group(row):
    p = Path(row["filepath"])
    if row["source"] == "sdfvd":
        stem = p.stem
        idx = stem[2:] if stem.startswith("vs") else stem[1:]
        return f"sdfvd_{idx}"
    else:
        sid = p.name.split("_")[0]
        return f"sf_{sid}"

tune_df["group"] = tune_df.apply(get_group, axis=1)

# Build 5 balanced stratified-grouped folds on tune-set:
# - 37 SDFVD pairs -> 5 folds of [8, 8, 7, 7, 7] pairs (so every fold has 7-8 real + 7-8 fake SDFVD)
# - 5 SF scene groups (019:15, 525:8, 210:8, 422:1, 621:1) -> assign 1 major group/combination per fold
#   Fold 0: 019 (15)
#   Fold 1: 525 (8)
#   Fold 2: 210 (8)
#   Fold 3: 422 (1)
#   Fold 4: 621 (1)
# Every fold gets 7-8 real SDFVD, 7-8 fake SDFVD, and >=1 SF clip, with zero group overlap!
import random
rng = random.Random(123)
sdfvd_groups = sorted({g for g in tune_df["group"] if g.startswith("sdfvd_")})
rng.shuffle(sdfvd_groups)

sf_groups_sorted = ["sf_019", "sf_525", "sf_210", "sf_422", "sf_621"]
group_to_fold = {}
for i, g in enumerate(sdfvd_groups):
    group_to_fold[g] = i % 5
for i, g in enumerate(sf_groups_sorted):
    if g in set(tune_df["group"]):
        group_to_fold[g] = i

tune_df["fold"] = tune_df["group"].map(group_to_fold)
print("\nTune-set 5-fold composition:")
for f in range(5):
    sub = tune_df[tune_df["fold"] == f]
    c = Counter(zip(sub["class"], sub["source"]))
    print(f"  Fold {f}: N={len(sub)} | {dict(sorted(c.items()))}")

def compute_auc(y_true, y_score):
    mask = ~np.isnan(y_score)
    y_true = np.asarray(y_true)[mask]
    y_score = np.asarray(y_score)[mask]
    n1 = int(np.sum(y_true == 1))
    n0 = int(np.sum(y_true == 0))
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = rankdata(y_score)
    r1 = np.sum(ranks[y_true == 1])
    u = r1 - n1 * (n1 + 1) / 2.0
    return float(u / (n0 * n1))

def compute_youden(y_true, y_score):
    mask = ~np.isnan(y_score)
    y_true = np.asarray(y_true)[mask]
    y_score = np.asarray(y_score)[mask]
    n1 = int(np.sum(y_true == 1))
    n0 = int(np.sum(y_true == 0))
    thresholds = np.unique(y_score)
    best_j, best_thr, best_tpr, best_fpr, best_acc = -1.0, 0.5, 0.0, 0.0, 0.0
    for thr in thresholds:
        pred = (y_score >= thr).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1))
        fp = np.sum((pred == 1) & (y_true == 0))
        tn = np.sum((pred == 0) & (y_true == 0))
        tpr = tp / n1
        fpr = fp / n0
        j = tpr - fpr
        acc = (tp + tn) / len(y_true)
        if j > best_j:
            best_j, best_thr, best_tpr, best_fpr, best_acc = j, float(thr), float(tpr), float(fpr), float(acc)
    return best_thr, best_j, best_tpr, best_fpr, best_acc

# 2. Task 3a: Evaluate visual_agent skip cutoffs 0.05, 0.10, 0.15, 0.20 on tune-set folds ONLY
cutoffs = [
    ("0.05", "eval_results/results_cutoff_005.csv"),
    ("0.10", "eval_results/results_cutoff_010.csv"),
    ("0.15", "eval_results/results_cutoff_015.csv"),
    ("0.20", "eval_results/results_cutoff_020.csv"),
]

print("\n=== TASK 3a: 5-FOLD CV ON TUNE-SET FOR VISUAL SKIP CUTOFF ===")
cutoff_results = {}
for label, csv_path in cutoffs:
    res_df = pd.read_csv(csv_path)
    # STRICT filter to tune_paths ONLY
    res_tune = res_df[res_df["path"].isin(tune_paths)].merge(
        tune_df[["filepath", "fold"]], left_on="path", right_on="filepath", how="inner"
    )
    assert len(res_tune) == 107

    fold_fused_aucs = []
    fold_visual_aucs = []
    fold_visual_active_aucs = []
    for f in range(5):
        sub = res_tune[res_tune["fold"] == f]
        y = (sub["label"] == "fake").astype(int).values
        s_fused = sub["score"].astype(float).values
        s_vis = sub["score__visual"].astype(float).values
        # Also check active-only visual AUC
        is_active = ~sub["skipped_agents"].str.contains('"visual"', na=False)
        s_vis_act = sub.loc[is_active, "score__visual"].astype(float).values
        y_act = (sub.loc[is_active, "label"] == "fake").astype(int).values

        fold_fused_aucs.append(compute_auc(y, s_fused))
        fold_visual_aucs.append(compute_auc(y, s_vis))
        fold_visual_active_aucs.append(compute_auc(y_act, s_vis_act))

    # Overall tune-set visual skip count
    n_skip = int(res_tune["skipped_agents"].str.contains('"visual"', na=False).sum())
    all_y = (res_tune["label"] == "fake").astype(int).values
    all_vis = res_tune["score__visual"].astype(float).values
    all_fused = res_tune["score"].astype(float).values

    print(f"\nCutoff {label} (skipped={n_skip}/107 = {n_skip/107*100:.1f}%):")
    for f in range(5):
        print(f"  Fold {f}: Fused AUC={fold_fused_aucs[f]:.4f} | Visual AUC(all)={fold_visual_aucs[f]:.4f} | Visual AUC(active)={fold_visual_active_aucs[f]:.4f}")
    print(f"  MEAN Fused AUC = {np.mean(fold_fused_aucs):.4f} (+/- {np.std(fold_fused_aucs):.4f})")
    print(f"  MEAN Visual AUC(all) = {np.mean(fold_visual_aucs):.4f} | min_fold = {np.min(fold_visual_aucs):.4f}")
    print(f"  MEAN Visual AUC(active) = {np.mean(fold_visual_active_aucs):.4f} | min_fold = {np.min(fold_visual_active_aucs):.4f}")
    print(f"  Pooled Tune Fused AUC = {compute_auc(all_fused*0 + all_y, all_fused):.4f} | Pooled Tune Visual AUC = {compute_auc(all_y, all_vis):.4f}")
    cutoff_results[label] = {
        "fold_fused": fold_fused_aucs,
        "fold_vis": fold_visual_aucs,
        "fold_vis_act": fold_visual_active_aucs,
        "mean_fused": float(np.mean(fold_fused_aucs)),
        "min_vis": float(np.min(fold_visual_aucs)),
        "res_tune": res_tune,
    }

# Pick winning cutoff: highest mean Fused AUC while keeping Visual AUC >= 0.50 in every fold (check both all and fallback if none >= 0.50 in every fold)
print("\n=== CHECKING CUTOFF ELIGIBILITY (Visual AUC >= 0.50 in EVERY fold) ===")
eligible = []
for lbl, info in cutoff_results.items():
    ok_all = all(v >= 0.50 for v in info["fold_vis"])
    ok_act = all(v >= 0.50 for v in info["fold_vis_act"])
    print(f"  Cutoff {lbl}: mean_fused={info['mean_fused']:.4f}, min_vis(all)={info['min_vis']:.4f} (all>=0.50? {ok_all}), min_vis(active)={min(info['fold_vis_act']):.4f} (act>=0.50? {ok_act})")
    if ok_all:
        eligible.append((info["mean_fused"], lbl))

if eligible:
    best_lbl = max(eligible)[1]
    print(f"Winner (Visual >= 0.50 in every fold): {best_lbl}")
else:
    # Fallback: pick highest mean_fused among non-inverted pooled visual >= 0.50
    best_lbl = max(cutoff_results.keys(), key=lambda k: cutoff_results[k]["mean_fused"])
    print(f"No cutoff achieved Visual >= 0.50 in every individual small fold; highest mean Fused AUC winner: {best_lbl}")

# 3. Task 3b: 5-fold CV for Youden's J threshold + SUSPICIOUS band on tune-set using winning cutoff
res_win = cutoff_results[best_lbl]["res_tune"]
print(f"\n=== TASK 3b: 5-FOLD CV YOUDEN THRESHOLDS ON TUNE-SET (Cutoff={best_lbl}) ===")
fold_thrs = []
fold_js = []
fold_val_aucs = []
fold_val_accs = []

for f in range(5):
    tr = res_win[res_win["fold"] != f]
    va = res_win[res_win["fold"] == f]
    y_tr = (tr["label"] == "fake").astype(int).values
    s_tr = tr["score"].astype(float).values
    y_va = (va["label"] == "fake").astype(int).values
    s_va = va["score"].astype(float).values

    thr, j_tr, tpr_tr, fpr_tr, acc_tr = compute_youden(y_tr, s_tr)
    auc_va = compute_auc(y_va, s_va)
    pred_va = (s_va >= thr).astype(int)
    acc_va = float(np.mean(pred_va == y_va))

    fold_thrs.append(thr)
    fold_js.append(j_tr)
    fold_val_aucs.append(auc_va)
    fold_val_accs.append(acc_va)
    print(f"  Fold {f}: train_youden_thr={thr:.4f} (train J={j_tr:.4f}, acc={acc_tr*100:.1f}%) | val AUC={auc_va:.4f}, val acc@thr={acc_va*100:.1f}%")

mean_thr = float(np.mean(fold_thrs))
std_thr = float(np.std(fold_thrs))
print(f"\nMean Youden Threshold across 5 tune folds: {mean_thr:.4f} (+/- {std_thr:.4f})")
print(f"Mean Val AUC: {np.mean(fold_val_aucs):.4f} | Mean Val Acc: {np.mean(fold_val_accs)*100:.1f}%")

# Test symmetric SUSPICIOUS band half-widths on tune-set (out-of-fold predictions using each fold's train thr +/- w)
print("\nEvaluating SUSPICIOUS band half-widths (+/- w around fold Youden thr) on out-of-fold tune predictions:")
for w in [0.02, 0.03, 0.04, 0.05]:
    counts_r = Counter()
    counts_f = Counter()
    for f in range(5):
        va = res_win[res_win["fold"] == f]
        thr = fold_thrs[f]
        r_thr = thr - w
        f_thr = thr + w
        for _, r in va.iterrows():
            sc = float(r["score"])
            pred = "REAL" if sc < r_thr else ("FAKE" if sc >= f_thr else "SUSPICIOUS")
            if r["label"] == "real":
                counts_r[pred] += 1
            else:
                counts_f[pred] += 1
    tot_susp = counts_r["SUSPICIOUS"] + counts_f["SUSPICIOUS"]
    strict_acc = (counts_r["REAL"] + counts_f["FAKE"]) / 107.0
    decided = 107 - tot_susp
    decided_acc = (counts_r["REAL"] + counts_f["FAKE"]) / decided if decided > 0 else 0.0
    non_real_fake = (counts_f["FAKE"] + counts_f["SUSPICIOUS"]) / 70.0
    non_real_real = (counts_r["FAKE"] + counts_r["SUSPICIOUS"]) / 37.0
    print(f"  +/- {w:.2f} (center {mean_thr:.4f} -> [{mean_thr-w:.4f}, {mean_thr+w:.4f}]): "
          f"Real={dict(counts_r)} | Fake={dict(counts_f)} | "
          f"Suspicious={tot_susp}/107 ({tot_susp/107*100:.1f}%) | StrictAcc={strict_acc*100:.1f}% | DecidedAcc={decided_acc*100:.1f}% | FakeNonReal={non_real_fake*100:.1f}% | RealFPR={non_real_real*100:.1f}%")
