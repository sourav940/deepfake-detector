import os
import sys
import time
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from core.pipeline import DeepfakePipeline
from core.fusion_graph import FusionLayer

# Let's inspect all 16 videos with 0 < cov <= 0.20
df0 = pd.read_csv("eval_results/results_before_visual_fix.csv")
v16 = df0[(df0["meta__visual__face_coverage"] > 0.0) & (df0["meta__visual__face_coverage"] <= 0.20)].copy()

print(f"Total candidate videos: {len(v16)}")
pipeline = DeepfakePipeline()

results = []
for idx, r in v16.iterrows():
    path = r["path"]
    t0 = time.time()
    out = pipeline.run(path)
    el = time.time() - t0
    v_score = out["agent_scores"].get("visual")
    v_skipped = out["skipped_agents"].get("visual")
    cov = out.get("agent_metadata", {}).get("visual", {}).get("face_coverage")
    print(f"[{len(results)+1}/{len(v16)}] {Path(path).name} | label={r['label']} | cov={cov} | v_score={v_score} | v_skipped={v_skipped} | fused_score={out['score']:.4f} | time={el:.1f}s")
    results.append({
        "path": path,
        "label": r["label"],
        "source": r["source"],
        "out": out
    })
