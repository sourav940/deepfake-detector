import math
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import rankdata

df = pd.read_csv("eval_results/test_expanded_results.csv")
print("Total test videos:", len(df), "| Errors:", int((df["verdict"] == "ERROR").sum()))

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

def prop_ci_wald(k, n, z=1.96):
    p = k / n
    se = math.sqrt(p * (1 - p) / n)
    moe = z * se
    return p, max(0.0, p - moe), min(1.0, p + moe), moe

def prop_ci_wilson(k, n, z=1.96):
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1 - p) / n) + (z**2 / (4 * n**2)))
    return p, center - half, center + half, half

y = (df["label"] == "fake").astype(int).values
s = df["score"].astype(float).values
pt_auc = auc(y, s)
lo_auc, hi_auc, se_auc = bootstrap_auc_ci(y, s)
print(f"Held-out Overall Fused ROC-AUC: {pt_auc:.4f} (95% CI: [{lo_auc:.4f}, {hi_auc:.4f}], SE={se_auc:.4f})")

sdf = df[df["source"] == "sdfvd"]
ys = (sdf["label"] == "fake").astype(int).values
ss = sdf["score"].astype(float).values
pt_sauc = auc(ys, ss)
lo_sauc, hi_sauc, se_sauc = bootstrap_auc_ci(ys, ss)
print(f"Held-out SDFVD-clean ROC-AUC: {pt_sauc:.4f} (95% CI: [{lo_sauc:.4f}, {hi_sauc:.4f}], N={len(sdf)}: {int((ys==0).sum())} real, {int((ys==1).sum())} fake)")

# Visual agent diagnostics (Task 7)
v_all = df["score__visual"].astype(float).values
v_act_mask = ~df["skipped_agents"].str.contains('"visual"', na=False)
print(f"Visual active: {int(v_act_mask.sum())}/{len(df)} ({v_act_mask.mean()*100:.1f}%) | Skipped: {int((~v_act_mask).sum())}/{len(df)} ({(~v_act_mask).mean()*100:.1f}%)")
print(f"Visual ROC-AUC (all test rows, skipped=0.5): {auc(y, v_all):.4f} (95% CI: {bootstrap_auc_ci(y, v_all)[:2]})")
print(f"Visual ROC-AUC (active rows only, N={int(v_act_mask.sum())}): {auc(y[v_act_mask], v_all[v_act_mask]):.4f}")
print(f"Visual ROC-AUC (SDFVD only, N={len(sdf)}): {auc(ys, sdf['score__visual'].astype(float).values):.4f}")

# Per-agent AUCs
for ag in ["visual", "temporal", "frequency", "audio", "universal"]:
    sc = df[f"score__{ag}"].astype(float).values
    act = ~df["skipped_agents"].str.contains(f'"{ag}"', na=False)
    print(f"  Agent {ag:10s}: active={int(act.sum()):3d}/102 | all_AUC={auc(y, sc):.4f} | mean_real={sc[y==0].mean():.4f} | mean_fake={sc[y==1].mean():.4f}")

# Confusion matrix
print("\nConfusion Matrix (real_thr=0.2364, fake_thr=0.2964):")
for lbl in ["real", "fake"]:
    sub = df[df["label"] == lbl]
    c = Counter(sub["verdict"])
    print(f"  Actual {lbl:4s} (N={len(sub):2d}): REAL={c['REAL']:2d}, SUSPICIOUS={c['SUSPICIOUS']:2d}, FAKE={c['FAKE']:2d}")

strict_k = int(((df["label"] == "real") & (df["verdict"] == "REAL")).sum() + ((df["label"] == "fake") & (df["verdict"] == "FAKE")).sum())
susp_n = int((df["verdict"] == "SUSPICIOUS").sum())
dec_n = len(df) - susp_n
maj_k = max(int((df["label"] == "real").sum()), int((df["label"] == "fake").sum()))

p_st, lo_w, hi_w, moe_w = prop_ci_wald(strict_k, len(df))
_, lo_wil, hi_wil, half_wil = prop_ci_wilson(strict_k, len(df))
worst_case_moe = 1.96 * math.sqrt(0.25 / len(df))

p_dec, lo_dw, hi_dw, moe_dw = prop_ci_wald(strict_k, dec_n)
_, lo_dwil, hi_dwil, half_dwil = prop_ci_wilson(strict_k, dec_n)

non_real_fake = int(((df["label"] == "fake") & (df["verdict"].isin(["FAKE", "SUSPICIOUS"]))).sum())
non_real_real = int(((df["label"] == "real") & (df["verdict"].isin(["FAKE", "SUSPICIOUS"]))).sum())

print(f"\nStrict Accuracy: {strict_k}/{len(df)} = {p_st*100:.1f}%")
print(f"  Wald 95% CI: [{lo_w*100:.1f}%, {hi_w*100:.1f}%] (actual MoE = +/- {moe_w*100:.2f}%, worst-case p=0.5 MoE at N=102 = +/- {worst_case_moe*100:.2f}%)")
print(f"  Wilson 95% CI: [{lo_wil*100:.1f}%, {hi_wil*100:.1f}%] (half-width = +/- {half_wil*100:.2f}%)")
print(f"Decided-Only Accuracy (excl. {susp_n} SUSPICIOUS): {strict_k}/{dec_n} = {p_dec*100:.1f}%")
print(f"  Wald 95% CI: [{lo_dw*100:.1f}%, {hi_dw*100:.1f}%] (MoE = +/- {moe_dw*100:.2f}%)")
print(f"  Wilson 95% CI: [{lo_dwil*100:.1f}%, {hi_dwil*100:.1f}%]")
print(f"Non-Real Recall on Fakes (FAKE+SUSP): {non_real_fake}/{int((df['label']=='fake').sum())} = {non_real_fake/int((df['label']=='fake').sum())*100:.1f}%")
print(f"Non-Real FPR on Reals (FAKE+SUSP): {non_real_real}/{int((df['label']=='real').sum())} = {non_real_real/int((df['label']=='real').sum())*100:.1f}%")
print(f"Majority-Class Baseline (always predict FAKE): {maj_k}/{len(df)} = {maj_k/len(df)*100:.1f}%")
