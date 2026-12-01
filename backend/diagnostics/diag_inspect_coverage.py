from pathlib import Path
import pandas as pd

p = Path("eval_results/results_before_visual_fix.csv")
if not p.exists():
    p = Path("backend/eval_results/results_before_visual_fix.csv")

df = pd.read_csv(p)
print("Total rows:", len(df))
low_cov = []
for idx, r in df.iterrows():
    cov = r["meta__visual__face_coverage"]
    n = r["meta__visual__n_frames"]
    faces = round(cov * n)
    if 0.0 < cov < 0.25:
        low_cov.append((r["path"], r["label"], r["source"], cov, n, faces))

print(f"Found {len(low_cov)} videos with 0 < cov < 0.25:")
for path, l, s, cov, n, faces in low_cov:
    print(f"{path} ({l}, {s}): cov={cov:.4f}, n={n}, faces={faces}")
