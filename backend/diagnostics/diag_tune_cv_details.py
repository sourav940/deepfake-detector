from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

split_df = pd.read_csv("eval_data/split_assignment.csv")
tune_df = split_df[split_df["split"] == "tune"].copy()
tune_paths = set(tune_df["filepath"].tolist())

def get_group(row):
    p = Path(row["filepath"])
    if row["source"] == "sdfvd":
        stem = p.stem
        idx = stem[2:] if stem.startswith("vs") else stem[1:]
        return f"sdfvd_{idx}"
    return f"sf_{p.name.split('_')[0]}"

tune_df["group"] = tune_df.apply(get_group, axis=1)

import random
rng = random.Random(123)
sdfvd_groups = sorted({g for g in tune_df["group"] if g.startswith("sdfvd_")})
rng.shuffle(sdfvd_groups)
sf_groups_sorted = ["sf_019", "sf_525", "sf_210", "sf_422", "sf_621"]
group_to_fold = {g: i % 5 for i, g in enumerate(sdfvd_groups)}
for i, g in enumerate(sf_groups_sorted):
    group_to_fold[g] = i
tune_df["fold"] = tune_df["group"].map(group_to_fold)

def compute_auc(y_true, y_score):
    mask = ~np.isnan(y_score)
    y_true = np.asarray(y_true)[mask]
    y_score = np.asarray(y_score)[mask]
    n1, n0 = int(np.sum(y_true == 1)), int(np.sum(y_true == 0))
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = rankdata(y_score)
    return float((np.sum(ranks[y_true == 1]) - n1 * (n1 + 1) / 2.0) / (n0 * n1))

# Check which tune-set videos change across cutoffs
df_before = pd.read_csv("eval_results/results_before_visual_fix.csv")
df_before_tune = df_before[df_before["path"].isin(tune_paths)]
low_cov = df_before_tune[(df_before_tune["meta__visual__face_coverage"] > 0) & (df_before_tune["meta__visual__face_coverage"] < 0.25)].copy()
low_cov["faces"] = (low_cov["meta__visual__face_coverage"] * low_cov["meta__visual__n_frames"]).round().astype(int)
print("Tune-set videos with 0 < face_coverage < 0.25:")
for _, r in low_cov.sort_values("meta__visual__face_coverage").iterrows():
    print(f"  {Path(r['path']).name:25s} | {r['label']:4s} | cov={r['meta__visual__face_coverage']:.4f} | faces={r['faces']}/{r['meta__visual__n_frames']}")

# Check 4/5 train-fold Visual AUCs vs 1/5 val-fold AUCs for each cutoff (including 0.05_1face)
for lbl, pth in [
    ("0.05 (1face)", "eval_results/results_cutoff_005_1face.csv"),
    ("0.05", "eval_results/results_cutoff_005.csv"),
    ("0.10", "eval_results/results_cutoff_010.csv"),
    ("0.15", "eval_results/results_cutoff_015.csv"),
    ("0.20", "eval_results/results_cutoff_020.csv"),
]:
    df = pd.read_csv(pth)
    df_t = df[df["path"].isin(tune_paths)].merge(tune_df[["filepath", "fold"]], left_on="path", right_on="filepath")
    tr_fused, tr_vis, va_fused, va_vis = [], [], [], []
    for f in range(5):
        tr = df_t[df_t["fold"] != f]
        va = df_t[df_t["fold"] == f]
        tr_fused.append(compute_auc((tr["label"]=="fake").astype(int), tr["score"].astype(float)))
        tr_vis.append(compute_auc((tr["label"]=="fake").astype(int), tr["score__visual"].astype(float)))
        va_fused.append(compute_auc((va["label"]=="fake").astype(int), va["score"].astype(float)))
        va_vis.append(compute_auc((va["label"]=="fake").astype(int), va["score__visual"].astype(float)))
    sk = int(df_t["skipped_agents"].str.contains('"visual"', na=False).sum())
    print(f"\nCutoff {lbl} (tune skipped={sk}/107):")
    print(f"  4/5 Train-folds: mean_fused={np.mean(tr_fused):.4f}, vis_per_fold={[round(x,4) for x in tr_vis]} (min={min(tr_vis):.4f})")
    print(f"  1/5 Val-folds:   mean_fused={np.mean(va_fused):.4f}, vis_per_fold={[round(x,4) for x in va_vis]} (min={min(va_vis):.4f})")
