import csv
import numpy as np
from scipy.stats import rankdata

def compute_auc(y, s):
    mask = ~np.isnan(s)
    y = y[mask]
    s = s[mask]
    n1 = int(np.sum(y == 1))
    n0 = int(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = rankdata(s)
    return float((np.sum(ranks[y == 1]) - n1 * (n1 + 1) / 2) / (n0 * n1))

with open('eval_results/results.csv', 'r', encoding='utf-8') as f:
    rows = [r for r in csv.DictReader(f) if r.get('verdict') != 'ERROR']

print(f"Total valid rows: {len(rows)}")

y_true = np.array([1 if r['label'] == 'fake' else 0 for r in rows])
v_scores = np.array([float(r['score__visual']) for r in rows])
v_xcep = np.array([float(r['meta__visual__xcep_mean']) for r in rows if r.get('meta__visual__xcep_mean')])
v_effnet = np.array([float(r['meta__visual__effnet_mean']) for r in rows if r.get('meta__visual__effnet_mean')])
v_clip = np.array([float(r['meta__visual__clip_mean']) for r in rows if r.get('meta__visual__clip_mean')])

print(f"Visual Agent Overall AUC: {compute_auc(y_true, v_scores):.4f}")
print(f"  effnet_mean AUC: {compute_auc(y_true, v_effnet):.4f}")
print(f"  xcep_mean AUC:   {compute_auc(y_true, v_xcep):.4f}")
print(f"  clip_mean AUC:   {compute_auc(y_true, v_clip):.4f}")

# Group by label
real_scores = [float(r['score__visual']) for r in rows if r['label'] == 'real']
fake_scores = [float(r['score__visual']) for r in rows if r['label'] == 'fake']
print(f"\nReal mean visual score: {np.mean(real_scores):.4f} (std: {np.std(real_scores):.4f})")
print(f"Fake mean visual score: {np.mean(fake_scores):.4f} (std: {np.std(fake_scores):.4f})")

# Look at face coverage
cov_real = [float(r['meta__visual__face_coverage']) for r in rows if r['label'] == 'real']
cov_fake = [float(r['meta__visual__face_coverage']) for r in rows if r['label'] == 'fake']
print(f"\nFace coverage Real: {np.mean(cov_real):.4f} (min: {np.min(cov_real):.4f}, max: {np.max(cov_real):.4f})")
print(f"Face coverage Fake: {np.mean(cov_fake):.4f} (min: {np.min(cov_fake):.4f}, max: {np.max(cov_fake):.4f})")

# Flag analysis
low_face_rows = [r for r in rows if 'low_face_coverage' in r.get('flags', '')]
print(f"\nVideos with 'low_face_coverage' flag: {len(low_face_rows)}")
low_face_real = sum(1 for r in low_face_rows if r['label'] == 'real')
low_face_fake = sum(1 for r in low_face_rows if r['label'] == 'fake')
print(f"  Real with low face: {low_face_real}, Fake with low face: {low_face_fake}")
print(f"  Mean visual score on low face: {np.mean([float(r['score__visual']) for r in low_face_rows]):.4f}")

# Breakdown by face coverage thresholds
for thr in [0.0, 0.1, 0.2, 0.3, 0.5]:
    sub = [r for r in rows if float(r.get('meta__visual__face_coverage', 0)) >= thr]
    y_sub = np.array([1 if r['label'] == 'fake' else 0 for r in sub])
    s_sub = np.array([float(r['score__visual']) for r in sub])
    n_r = sum(1 for r in sub if r['label'] == 'real')
    n_f = sum(1 for r in sub if r['label'] == 'fake')
    auc = compute_auc(y_sub, s_sub)
    print(f"Coverage >= {thr:.1f} (N={len(sub)}, Real={n_r}, Fake={n_f}): AUC = {auc:.4f}")

# Look at temporal agent for comparison
temp_skips = sum(1 for r in rows if 'temporal' in r.get('skipped_agents', ''))
print(f"\nTemporal agent skipped count: {temp_skips}/{len(rows)}")

# Let's inspect rows with face_coverage == 0
cov0_rows = [r for r in rows if float(r.get('meta__visual__face_coverage', 1.0)) == 0.0]
print(f"\nFace coverage == 0.0 rows (N={len(cov0_rows)}):")
for r in cov0_rows[:8]:
    print(f"  {r['source']:14s} | {r['label']:4s} | {r['path'][-30:]} | visual: {r['score__visual']} | eff: {r['meta__visual__effnet_mean']} | xcep: {r['meta__visual__xcep_mean']} | clip: {r['meta__visual__clip_mean']}")
