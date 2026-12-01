import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from loguru import logger
from scipy.stats import rankdata

logger.remove()
logger.add(sys.stderr, level="WARNING")

from core.video_loader import VideoLoader
from core.preprocessor import Preprocessor
from agents.temporal_agent import TemporalAgent

# 1. Load split strictly filtered to tune-set ONLY
split_df = pd.read_csv("eval_data/split_assignment.csv")
tune_df = split_df[split_df["split"] == "tune"].copy()
tune_paths = set(tune_df["filepath"].tolist())
assert len(tune_paths) == 154, len(tune_paths)

# Load pre-computed agent scores on tune-set (from 0.15 baseline) so we can also check fused impact
df_111 = pd.read_csv("eval_results/results_cutoff_015.csv")
df_111 = df_111[df_111["path"].isin(tune_paths)]
df_43 = pd.read_csv("eval_results/tune_new43_015.csv")
tune_base = pd.concat([df_111, df_43], ignore_index=True).drop_duplicates(subset=["path"])
assert len(tune_base) == 154

def get_group(row):
    p = Path(row["filepath"])
    if row["source"] == "sdfvd":
        stem = p.stem
        idx = stem[2:] if stem.startswith("vs") else stem[1:]
        return f"sdfvd_{idx}"
    return f"sf_{p.name.split('_')[0]}"

tune_df["group"] = tune_df.apply(get_group, axis=1)
rng = random.Random(42)
sdfvd_groups = sorted({g for g in tune_df["group"] if g.startswith("sdfvd_")}, key=lambda x: int(x.split("_")[1]))
sf_groups = sorted({g for g in tune_df["group"] if g.startswith("sf_")})
rng.shuffle(sdfvd_groups)
rng.shuffle(sf_groups)
group_to_fold = {g: i % 5 for i, g in enumerate(sdfvd_groups)}
for i, g in enumerate(sf_groups):
    group_to_fold[g] = i % 5
tune_df["fold"] = tune_df["group"].map(group_to_fold)

tune_merged = tune_base.merge(tune_df[["filepath", "fold"]], left_on="path", right_on="filepath", how="inner")
assert len(tune_merged) == 154

# 2. Identify non-face tune videos (where visual was skipped OR temporal was previously skipped; let's check both!)
vis_skipped = tune_merged["skipped_agents"].str.contains('"visual"', na=False)
tmp_skipped = tune_merged["skipped_agents"].str.contains('"temporal"', na=False)
print(f"Tune-set: total=154 | visual_skipped={int(vis_skipped.sum())} | temporal_prev_skipped={int(tmp_skipped.sum())}")

# Run VideoLoader + Preprocessor + TemporalAgent (flow_only vs combined) on all tune clips where temporal was skipped
# (and also check face-ROI clips to verify time-normalization didn't break face mode)
loader = VideoLoader()
prep = Preprocessor()
agent_flow_only = TemporalAgent(fallback_flow_only=True)
agent_combined = TemporalAgent(fallback_flow_only=False)

records = []
for idx, r in tune_merged.iterrows():
    p = r["path"]
    was_vis_skip = '"visual"' in str(r["skipped_agents"])
    was_tmp_skip = '"temporal"' in str(r["skipped_agents"])
    if not was_tmp_skip and not was_vis_skip:
        # Keep existing temporal score when temporal already ran on faces, or re-run to verify time norm
        pass
    vd = loader.load(p)
    pd_data = prep.run(vd)
    res_flow = agent_flow_only.run(pd_data)
    res_comb = agent_combined.run(pd_data)
    records.append({
        "path": p,
        "label": r["label"],
        "source": r["source"],
        "fold": int(r["fold"]),
        "was_vis_skip": was_vis_skip,
        "was_tmp_skip": was_tmp_skip,
        "is_fallback": bool(res_comb.metadata.get("full_frame_fallback", False)),
        "score_flow_only": float(res_flow.score),
        "conf_flow_only": float(res_flow.confidence),
        "score_combined": float(res_comb.score),
        "conf_combined": float(res_comb.confidence),
        "flow_score_raw": res_comb.metadata.get("optical_flow_score"),
        "td_score_raw": res_comb.metadata.get("temporal_diff_score"),
        "skipped": res_comb.skipped,
        "score__frequency": float(r["score__frequency"]),
        "conf__frequency": float(r["conf__frequency"]),
        "score__universal": float(r["score__universal"]),
        "conf__universal": float(r["conf__universal"]),
        "score__visual": float(r["score__visual"]),
        "conf__visual": float(r["conf__visual"]),
        "score__audio": float(r["score__audio"]),
        "conf__audio": float(r["conf__audio"]),
        "weight_profile": r["weight_profile"],
        "skipped_agents": r["skipped_agents"],
        "orig_fused": float(r["score"]),
    })

rec_df = pd.DataFrame(records)
rec_df.to_csv("diagnostics/tune_temporal_fallback_cache.csv", index=False)

def compute_auc(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    mask = ~np.isnan(y_score)
    y_true, y_score = y_true[mask], y_score[mask]
    n1, n0 = int((y_true == 1).sum()), int((y_true == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(y_score)
    return float((r[y_true == 1].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1))

# Subset of non-face tune videos (both where temporal fell back AND where visual skipped)
for sub_name, mask in [
    ("Temporal-Fallback (valid_faces < 2)", rec_df["is_fallback"]),
    ("Visual-Skipped (no_face / <0.15)", rec_df["was_vis_skip"]),
]:
    sub = rec_df[mask]
    y_rf = (sub["label"] == "fake").astype(int).values
    y_src = (sub["source"] == "synthforensics").astype(int).values
    print(f"\n=== TASK 2 SOURCE-LEAKAGE CHECK: {sub_name} (N={len(sub)}: {(y_rf==0).sum()} real, {(y_rf==1).sum()} fake | {(y_src==0).sum()} SDFVD, {(y_src==1).sum()} SF) ===")
    for col, cname in [("score_flow_only", "(a) Optical-Flow-Only"), ("score_combined", "(b) Combined 0.667/0.333")]:
        auc_rf = compute_auc(y_rf, sub[col])
        auc_src = compute_auc(y_src, sub[col])
        auc_src_sym = max(auc_src, 1.0 - auc_src)
        # Also check within SDFVD-only inside non-face subset!
        sdf_sub = sub[sub["source"] == "sdfvd"]
        auc_sdf = compute_auc((sdf_sub["label"] == "fake").astype(int), sdf_sub[col])
        print(f"  {cname:26s}: Real-vs-Fake AUC={auc_rf:.4f} | SDFVD-only AUC={auc_sdf:.4f} | Source-ID (SF vs SDFVD) AUC={auc_src:.4f} (|sym|={auc_src_sym:.4f})")

# Task 3: 5-Fold CV on non-face tune videos (using was_vis_skip AND is_fallback)
print("\n=== TASK 3: 5-FOLD CV ON TUNE NON-FACE VIDEOS ===")
for sub_name, mask in [
    ("Temporal-Fallback (valid_faces < 2)", rec_df["is_fallback"]),
    ("Visual-Skipped (no_face)", rec_df["was_vis_skip"]),
]:
    sub = rec_df[mask]
    print(f"\nSubset: {sub_name} (N={len(sub)})")
    for col, cname in [("score_flow_only", "(a) Optical-Flow-Only"), ("score_combined", "(b) Combined 0.667/0.333")]:
        fold_aucs = []
        for f in range(5):
            vf = sub[sub["fold"] == f]
            auc_f = compute_auc((vf["label"] == "fake").astype(int), vf[col])
            fold_aucs.append(auc_f)
        valid_aucs = [x for x in fold_aucs if not np.isnan(x)]
        print(f"  {cname:26s}: folds={[round(x,4) if not np.isnan(x) else 'N/A' for x in fold_aucs]} | Mean={np.mean(valid_aucs):.4f} (+/- {np.std(valid_aucs):.4f})")
