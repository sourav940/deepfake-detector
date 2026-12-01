import os
import sys
import time
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from core.pipeline import DeepfakePipeline

videos_1face = [
    "eval_data/real/sdfvd/v45.mp4",
    "eval_data/real/sdfvd/v11.mp4",
    "eval_data/real/sdfvd/v9.mp4",
    "eval_data/real/sdfvd/v39.mp4",
    "eval_data/fake/sdfvd/vs47.mp4",
    "eval_data/real/sdfvd/v47.mp4",
    "eval_data/real/sdfvd/v19.mp4",
    "eval_data/real/sdfvd/v14.mp4",
    "eval_data/real/sdfvd/v46.mp4",
    "eval_data/fake/sdfvd/vs11.mp4",
]

pipeline = DeepfakePipeline()

print("=== TESTING 1-FACE VIDEOS ===")
for vpath in videos_1face:
    res = pipeline.run(vpath)
    v_score = res["agent_scores"].get("visual")
    v_skipped = res["skipped_agents"].get("visual")
    fused_score = res["score"]
    meta = res.get("agent_metadata", {}).get("visual", {})
    cov = meta.get("face_coverage")
    print(f"{Path(vpath).name}: cov={cov}, v_score={v_score}, v_skipped={v_skipped}, fused={fused_score:.4f}, verdict={res['verdict']}")
