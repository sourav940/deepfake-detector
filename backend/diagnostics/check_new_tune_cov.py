import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from loguru import logger
logger.remove()
logger.add(sys.stderr, level="WARNING")

from core.video_loader import VideoLoader
from core.preprocessor import Preprocessor
from core.pipeline import DeepfakePipeline
from evaluation.run_eval import flatten_metadata, AGENTS

split_df = pd.read_csv("eval_data/split_assignment.csv")
tune_paths = set(split_df[split_df["split"] == "tune"]["filepath"].tolist())
assert len(tune_paths) == 154

# Check which tune_paths already exist in results_cutoff_015.csv
df_015 = pd.read_csv("eval_results/results_cutoff_015.csv")
have_paths = set(df_015["path"].tolist())
missing_tune = sorted(tune_paths - have_paths)
print(f"Tune-set total: {len(tune_paths)} | Already evaluated in 015: {len(tune_paths & have_paths)} | New to evaluate: {len(missing_tune)}")

# Quick check of face coverage on missing_tune
loader = VideoLoader()
prep = Preprocessor()
borderline = []
for p in missing_tune:
    vd = loader.load(p)
    pd_data = prep.run(vd)
    n_f = len(pd_data.face_crops_224)
    v_f = sum(pd_data.face_detected_mask) if pd_data.face_detected_mask else 0
    cov = v_f / max(n_f, 1)
    if 0.0 < cov < 0.20:
        borderline.append((p, cov, v_f, n_f))
print(f"Missing tune clips with 0 < cov < 0.20: {len(borderline)}")
for b in borderline:
    print(" ", b)
