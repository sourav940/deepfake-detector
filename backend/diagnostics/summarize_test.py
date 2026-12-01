import pandas as pd
from collections import Counter
from scipy.stats import rankdata

df = pd.read_csv("eval_results/test_results.csv")
print("Total test videos:", len(df), "| Errors:", int((df["verdict"] == "ERROR").sum()))

def auc(y, s):
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1))

y = (df["label"] == "fake").astype(int).values
s = df["score"].astype(float).values
print(f"Held-out Overall Fused ROC-AUC: {auc(y, s):.4f}")

sdf = df[df["source"] == "sdfvd"]
ys = (sdf["label"] == "fake").astype(int).values
ss = sdf["score"].astype(float).values
print(f"Held-out SDFVD-clean ROC-AUC: {auc(ys, ss):.4f} (N={len(sdf)}: {int((ys==0).sum())} real, {int((ys==1).sum())} fake)")

for lbl in ["real", "fake"]:
    sub = df[df["label"] == lbl]
    c = Counter(sub["verdict"])
    print(f"Actual {lbl:4s} (N={len(sub):2d}): REAL={c['REAL']:2d}, SUSPICIOUS={c['SUSPICIOUS']:2d}, FAKE={c['FAKE']:2d}")

strict_correct = int(((df["label"] == "real") & (df["verdict"] == "REAL")).sum() + ((df["label"] == "fake") & (df["verdict"] == "FAKE")).sum())
susp_total = int((df["verdict"] == "SUSPICIOUS").sum())
decided_n = len(df) - susp_total
non_real_fake = int(((df["label"] == "fake") & (df["verdict"].isin(["FAKE", "SUSPICIOUS"]))).sum())
non_real_real = int(((df["label"] == "real") & (df["verdict"].isin(["FAKE", "SUSPICIOUS"]))).sum())
maj_count = max(int((df["label"] == "real").sum()), int((df["label"] == "fake").sum()))

print(f"Strict accuracy (exact REAL/FAKE): {strict_correct}/{len(df)} = {strict_correct/len(df)*100:.1f}%")
print(f"Decided-only accuracy (excl. SUSPICIOUS): {strict_correct}/{decided_n} = {strict_correct/decided_n*100:.1f}%")
print(f"Non-real recall on Fakes (FAKE+SUSP): {non_real_fake}/{int((df['label']=='fake').sum())} = {non_real_fake/int((df['label']=='fake').sum())*100:.1f}%")
print(f"Non-real FPR on Reals (FAKE+SUSP): {non_real_real}/{int((df['label']=='real').sum())} = {non_real_real/int((df['label']=='real').sum())*100:.1f}%")
print(f"Majority-class baseline (predict all fake): {maj_count}/{len(df)} = {maj_count/len(df)*100:.1f}%")
