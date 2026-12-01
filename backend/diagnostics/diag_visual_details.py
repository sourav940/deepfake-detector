import csv
import numpy as np
from scipy.stats import rankdata

def compute_auc(y, s):
    mask = ~np.isnan(s)
    y = np.array(y)[mask]
    s = np.array(s)[mask]
    n1 = int(np.sum(y == 1))
    n0 = int(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = rankdata(s)
    return float((np.sum(ranks[y == 1]) - n1 * (n1 + 1) / 2) / (n0 * n1))

with open('eval_results/results.csv', 'r', encoding='utf-8') as f:
    rows = [r for r in csv.DictReader(f) if r.get('verdict') != 'ERROR']

print(f"Total valid rows: {len(rows)}")

# Let's inspect the correlation between flags, label, and visual score
low_cov = [1 if 'low_face_coverage' in r.get('flags', '') else 0 for r in rows]
high_fb = [1 if 'fallback_frames_high' in r.get('flags', '') else 0 for r in rows]
labels = [1 if r['label'] == 'fake' else 0 for r in rows]
v_scores = [float(r['score__visual']) for r in rows]
face_covs = [float(r.get('meta__visual__face_coverage', 0.0)) for r in rows]
eff_means = [float(r['meta__visual__effnet_mean']) for r in rows]
xcep_means = [float(r['meta__visual__xcep_mean']) for r in rows]
clip_means = [float(r['meta__visual__clip_mean']) for r in rows]

print("\n--- Correlation Analysis ---")
print(f"Correlation(low_face_coverage, label=fake): {np.corrcoef(low_cov, labels)[0, 1]:.4f}")
print(f"Correlation(low_face_coverage, visual_score): {np.corrcoef(low_cov, v_scores)[0, 1]:.4f}")
print(f"Correlation(fallback_frames_high, label=fake): {np.corrcoef(high_fb, labels)[0, 1]:.4f}")
print(f"Correlation(fallback_frames_high, visual_score): {np.corrcoef(high_fb, v_scores)[0, 1]:.4f}")
print(f"Correlation(face_coverage, label=fake): {np.corrcoef(face_covs, labels)[0, 1]:.4f}")
print(f"Correlation(face_coverage, visual_score): {np.corrcoef(face_covs, v_scores)[0, 1]:.4f}")

# Mean scores across flag subsets
print("\n--- Subsets Mean Scores ---")
r_low = [s for s, r, l in zip(v_scores, rows, low_cov) if r['label'] == 'real' and l == 1]
f_low = [s for s, r, l in zip(v_scores, rows, low_cov) if r['label'] == 'fake' and l == 1]
r_normal = [s for s, r, l in zip(v_scores, rows, low_cov) if r['label'] == 'real' and l == 0]
f_normal = [s for s, r, l in zip(v_scores, rows, low_cov) if r['label'] == 'fake' and l == 0]

print(f"Real with low_face_coverage (N={len(r_low)}): mean visual score = {np.mean(r_low):.4f}")
print(f"Fake with low_face_coverage (N={len(f_low)}): mean visual score = {np.mean(f_low):.4f}")
print(f"Real with normal face coverage (N={len(r_normal)}): mean visual score = {np.mean(r_normal):.4f}")
print(f"Fake with normal face coverage (N={len(f_normal)}): mean visual score = {np.mean(f_normal):.4f}")

# Model means on face_coverage == 0 vs face_coverage > 0.5
cov0 = [r for r in rows if float(r.get('meta__visual__face_coverage', 1.0)) == 0.0]
cov_high = [r for r in rows if float(r.get('meta__visual__face_coverage', 0.0)) >= 0.5]

print("\n--- Model Behavior on Fallback vs Detected Faces ---")
print(f"Fallback frames (cov=0, N={len(cov0)}):")
print(f"  effnet: {np.mean([float(r['meta__visual__effnet_mean']) for r in cov0]):.4f}")
print(f"  xcep:   {np.mean([float(r['meta__visual__xcep_mean']) for r in cov0]):.4f}")
print(f"  clip:   {np.mean([float(r['meta__visual__clip_mean']) for r in cov0]):.4f}")

print(f"Detected faces (cov>=0.5, N={len(cov_high)}):")
print(f"  effnet: {np.mean([float(r['meta__visual__effnet_mean']) for r in cov_high]):.4f}")
print(f"  xcep:   {np.mean([float(r['meta__visual__xcep_mean']) for r in cov_high]):.4f}")
print(f"  clip:   {np.mean([float(r['meta__visual__clip_mean']) for r in cov_high]):.4f}")

# What happens if Visual Agent skips when face_coverage < 0.20?
# In rows where face_coverage >= 0.20:
print("\n--- Visual Agent Performance on Active Videos (face_coverage >= 0.20) ---")
act_20 = [r for r in rows if float(r.get('meta__visual__face_coverage', 0.0)) >= 0.20]
y_act = [1 if r['label'] == 'fake' else 0 for r in act_20]
s_act = [float(r['score__visual']) for r in act_20]
print(f"Active N={len(act_20)}: Visual AUC = {compute_auc(y_act, s_act):.4f}")
print(f"  Active effnet AUC = {compute_auc(y_act, [float(r['meta__visual__effnet_mean']) for r in act_20]):.4f}")
print(f"  Active xcep AUC   = {compute_auc(y_act, [float(r['meta__visual__xcep_mean']) for r in act_20]):.4f}")
print(f"  Active clip AUC   = {compute_auc(y_act, [float(r['meta__visual__clip_mean']) for r in act_20]):.4f}")
