from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import rankdata

df = pd.read_csv("eval_results/test_expanded_lr_heads_results.csv")
df_prev = pd.read_csv("eval_results/test_expanded_temporal_fallback_results.csv")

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
    return float(lo), float(hi)

def summarize_subset(name, sub):
    y = (sub["label"] == "fake").astype(int).values
    s = sub["score"].astype(float).values
    lo_a, hi_a = bootstrap_auc_ci(y, s)
    strict_k = int(((sub["label"] == "real") & (sub["verdict"] == "REAL")).sum() +
                   ((sub["label"] == "fake") & (sub["verdict"] == "FAKE")).sum())
    susp_n = int((sub["verdict"] == "SUSPICIOUS").sum())
    dec_n = len(sub) - susp_n
    non_real_fake = int(((sub["label"] == "fake") & (sub["verdict"].isin(["FAKE", "SUSPICIOUS"]))).sum())
    non_real_real = int(((sub["label"] == "real") & (sub["verdict"].isin(["FAKE", "SUSPICIOUS"]))).sum())
    print(f"=== {name} (N={len(sub)}: {(y==0).sum()} real, {(y==1).sum()} fake) ===")
    print(f"  Fused ROC-AUC: {auc(y, s):.4f} (95% CI: [{lo_a:.4f}, {hi_a:.4f}])")
    print(f"  Strict Accuracy: {strict_k}/{len(sub)} = {strict_k/len(sub)*100:.1f}%")
    print(f"  Decided-Only Accuracy: {strict_k}/{dec_n} = {strict_k/dec_n*100:.1f}% (excl. {susp_n} SUSPICIOUS)")
    print(f"  Non-real Recall (FAKE+SUSP on Fakes): {non_real_fake}/{(y==1).sum()} = {non_real_fake/(y==1).sum()*100:.1f}%")
    print(f"  Non-real FPR (FAKE+SUSP on Reals): {non_real_real}/{(y==0).sum()} = {non_real_real/(y==0).sum()*100:.1f}%")
    for lbl in ["real", "fake"]:
        c = Counter(sub[sub["label"] == lbl]["verdict"].tolist())
        print(f"    actual {lbl:4s}: REAL={c['REAL']:2d}, SUSPICIOUS={c['SUSPICIOUS']:2d}, FAKE={c['FAKE']:2d}")

y = (df["label"] == "fake").astype(int).values
nf_mask = df["skipped_agents"].str.contains('"visual"', na=False)
vis_act = ~nf_mask
sdf_mask = df["source"] == "sdfvd"

print("Total test videos:", len(df), "| Errors:", int((df["verdict"] == "ERROR").sum()))

summarize_subset("OVERALL HELD-OUT", df)
summarize_subset("NON-FACE SUBSET (Visual Skipped)", df[nf_mask])
summarize_subset("FACE SUBSET (Visual Active)", df[vis_act])

ys = (df.loc[sdf_mask, "label"] == "fake").astype(int).values
ss = df.loc[sdf_mask, "score"].astype(float).values
lo_s, hi_s = bootstrap_auc_ci(ys, ss)
print(f"\n=== SDFVD-CLEAN SUBSET (N={int(sdf_mask.sum())}: {(ys==0).sum()} real, {(ys==1).sum()} fake) ===")
print(f"  SDFVD-clean Fused ROC-AUC: {auc(ys, ss):.4f} (95% CI: [{lo_s:.4f}, {hi_s:.4f}])")

print("\n=== VISUAL & UNIVERSAL STANDALONE HELD-OUT AUCs ===")
# Visual
v_all = df["score__visual"].astype(float).values
v_lo, v_hi = bootstrap_auc_ci(y, v_all)
v_act_auc = auc(y[vis_act], v_all[vis_act])
v_act_lo, v_act_hi = bootstrap_auc_ci(y[vis_act], v_all[vis_act])
v_sdf_auc = auc(ys, df.loc[sdf_mask, "score__visual"].astype(float).values)
v_prev_act = auc(y[vis_act], df_prev.loc[vis_act, "score__visual"].astype(float).values)
print(f"Visual (all 102, skipped=0.5): AUC={auc(y, v_all):.4f} (95% CI [{v_lo:.4f}, {v_hi:.4f}]) | prev={auc(y, df_prev['score__visual'].astype(float).values):.4f}")
print(f"Visual (active N=31: 8R/23F): AUC={v_act_auc:.4f} (95% CI [{v_act_lo:.4f}, {v_act_hi:.4f}]) | prev={v_prev_act:.4f}")
print(f"Visual (SDFVD only N=42)    : AUC={v_sdf_auc:.4f} | mean_R={v_all[(y==0)&vis_act].mean():.4f} | mean_F={v_all[(y==1)&vis_act].mean():.4f}")

# Universal
u_all = df["score__universal"].astype(float).values
u_lo, u_hi = bootstrap_auc_ci(y, u_all)
u_nf_auc = auc(y[nf_mask], u_all[nf_mask])
u_sdf_auc = auc(ys, df.loc[sdf_mask, "score__universal"].astype(float).values)
u_src_auc = auc((df["source"] == "synthforensics").astype(int).values, u_all)
print(f"Universal (all 102)         : AUC={auc(y, u_all):.4f} (95% CI [{u_lo:.4f}, {u_hi:.4f}]) | prev={auc(y, df_prev['score__universal'].astype(float).values):.4f}")
print(f"Universal (non-face N=71)   : AUC={u_nf_auc:.4f} | prev={auc(y[nf_mask], df_prev.loc[nf_mask, 'score__universal'].astype(float).values):.4f}")
print(f"Universal (SDFVD only N=42) : AUC={u_sdf_auc:.4f} | Source-ID AUC={u_src_auc:.4f} | mean_R={u_all[y==0].mean():.4f} | mean_F={u_all[y==1].mean():.4f}")
