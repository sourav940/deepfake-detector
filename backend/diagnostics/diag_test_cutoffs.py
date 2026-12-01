import os
import sys
import time
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from core.pipeline import DeepfakePipeline

# The 5 videos with valid_faces >= 2 and 0 < cov < 0.20:
videos_to_test = [
    "eval_data/fake/sdfvd/vs24.mp4",
    "eval_data/fake/sdfvd/vs45.mp4",
    "eval_data/fake/sdfvd/vs43.mp4",
    "eval_data/real/sdfvd/v7.mp4",
    "eval_data/real/sdfvd/v51.mp4",
]

# Let's also include the 1-face videos to see what visual scores they would get if valid_faces check is bypassed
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

# First, test the 5 videos when visual_agent skip condition allows them (e.g. cutoff = 0.05)
print("=== TESTING 5 VIDEOS WITH valid_faces >= 2 ===")
for vpath in videos_to_test:
    res = pipeline.run(vpath)
    v_score = res["agent_scores"].get("visual")
    v_skipped = res["skipped_agents"].get("visual")
    fused_score = res["score"]
    meta = res.get("agent_metadata", {}).get("visual", {})
    cov = meta.get("face_coverage")
    print(f"{Path(vpath).name}: cov={cov}, v_score={v_score}, v_skipped={v_skipped}, fused={fused_score:.4f}, verdict={res['verdict']}")
