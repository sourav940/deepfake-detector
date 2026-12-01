import math
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import rankdata

df = pd.read_csv("eval_results/test_expanded_temporal_fallback_results.csv")
df_prev = pd.read_csv("eval_results/test_expanded_results.csv")

def auc(y, s):
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1))

def bootstrap_auc_ci(y, s, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    aucs = []
    for _ in range(n_boot):
        bp = rng.choice(idx_pos, size=len(idx_pos), replace=True)
        bn = rng.choice(idx_neg, size=len(idx_neg), replace=True)
        bi = np.concatenate([bp, bn])
        aucs.append(auc(y[bi], s[bi]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(lo), float(hi), float(np.std(aucs))

def summarize_subset(name, sub):
    y = (sub["label"] == "fake").astype(int).values
    s = sub["score"].astype(float).values
    pt_auc = auc(y, s)
    lo_a, hi_a, _ = bootstrap_auc_ci(y, s)
    strict_k = int(((sub["label"] == "real") & (sub["verdict"] == "REAL")).sum() +
                   ((sub["label"] == "fake") & (sub["verdict"] == "FAKE")).sum())
    susp_n = int((sub["verdict"] == "SUSPICIOUS").sum())
    dec_n = len(sub) - susp_n
    non_real_fake = int(((sub["label"] == "fake") & (sub["verdict"].isin(["FAKE", "SUSPICIOUS"]))).sum())
    non_real_real = int(((sub["label"] == "real") & (sub["verdict"].isin(["FAKE", "SUSPICIOUS"]))).sum())
    print(f"=== {name} (N={len(sub)}: {(y==0).sum()} real, {(y==1).sum()} fake) ===")
    print(f"  Fused ROC-AUC: {pt_auc:.4f} (95% CI: [{lo_a:.4f}, {hi_a:.4f}])")
    print(f"  Strict Accuracy: {strict_k}/{len(sub)} = {strict_k/len(sub)*100:.1f}%")
    print(f"  Decided-Only Accuracy: {strict_k}/{dec_n} = {strict_k/dec_n*100:.1f}% (excl. {susp_n} SUSPICIOUS)")
    print(f"  Non-real Recall (FAKE+SUSP on Fakes): {non_real_fake}/{(y==1).sum()} = {non_real_fake/(y==1).sum()*100:.1f}%")
    print(f"  Non-real FPR (FAKE+SUSP on Reals): {non_real_real}/{(y==0).sum()} = {non_real_real/(y==0).sum()*100:.1f}%")
    for lbl in ["real", "fake"]:
        c = Counter(sub[sub["label"] == lbl]["verdict"].tolist())
        print(f"    actual {lbl:4s}: REAL={c['REAL']:2d}, SUSPICIOUS={c['SUSPICIOUS']:2d}, FAKE={c['FAKE']:2d}")

print("Total test videos:", len(df), "| Errors:", int((df["verdict"] == "ERROR").sum()))
print("Temporal skipped count:", int(df["skipped_agents"].str.contains('"temporal"', na=False).sum()))
print("Temporal fallback count:", int(df["meta__temporal__full_frame_fallback"].fillna(False).astype(bool).sum()))

summarize_subset("OVERALL HELD-OUT", df)

nf_mask = df["skipped_agents"].str.contains('"visual"', na=False)
summarize_subset("NON-FACE SUBSET (Visual Skipped)", df[nf_mask])
summarize_subset("FACE SUBSET (Visual Active)", df[~nf_mask])

sdf = df[df["source"] == "sdfvd"]
ys = (sdf["label"] == "fake").astype(int).values
ss = sdf["score"].astype(float).values
lo_s, hi_s, _ = bootstrap_auc_ci(ys, ss)
print(f"\n=== SDFVD-CLEAN SUBSET (N={len(sdf)}: {(ys==0).sum()} real, {(ys==1).sum()} fake) ===")
print(f"  SDFVD-clean Fused ROC-AUC: {auc(ys, ss):.4f} (95% CI: [{lo_s:.4f}, {hi_s:.4f}])")

# Also inspect Temporal's standalone behavior on held-out non-face videos
nf = df[nf_mask]
y_nf = (nf["label"] == "fake").astype(int).values
y_src_nf = (nf["source"] == "synthforensics").astype(int).values
s_tmp_nf = nf["score__temporal"].astype(float).values
nf_sdf = nf[nf["source"] == "sdfvd"]
print(f"\n=== TEMPORAL ALONE ON HELD-OUT NON-FACE (N={len(nf)}) ===")
print(f"  Temporal Real-vs-Fake AUC: {auc(y_nf, s_tmp_nf):.4f}")
print(f"  Temporal SDFVD-only AUC (N={len(nf_sdf)}): {auc((nf_sdf['label']=='fake').astype(int).values, nf_sdf['score__temporal'].astype(float).values):.4f}")
print(f"  Temporal Source-ID AUC (SF vs SDFVD): {auc(y_src_nf, s_tmp_nf):.4f}")
print(f"  Mean Temporal score: real={s_tmp_nf[y_nf==0].mean():.4f} | fake={s_tmp_nf[y_nf==1].mean():.4f}")
