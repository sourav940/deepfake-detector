import os
import sys
import time
import json
import csv
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from core.pipeline import DeepfakePipeline
from evaluation.run_eval import flatten_metadata, AGENTS

# Load baseline 0.20 results
baseline_df = pd.read_csv("eval_results/results_cutoff_020.csv")

# We want exact rows for candidate videos when visual is active
candidates_ge2 = [
    "eval_data/fake/sdfvd/vs24.mp4",
    "eval_data/fake/sdfvd/vs45.mp4",
    "eval_data/fake/sdfvd/vs43.mp4",
    "eval_data/real/sdfvd/v7.mp4",
    "eval_data/real/sdfvd/v51.mp4",
]

candidates_1face = [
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

# Ensure visual agent in code does not skip them
# We will temporarily ensure visual agent allows them
pipeline = DeepfakePipeline()

def run_and_format(vpath, manifest_df):
    t0 = time.time()
    res = pipeline.run(vpath)
    t_elapsed = time.time() - t0
    
    # Match path in manifest
    # manifest paths might use backslashes or forward slashes
    norm_path = str(Path(vpath))
    # find row in baseline_df
    matching = baseline_df[baseline_df["path"].apply(lambda p: str(Path(p))) == norm_path]
    if len(matching) == 0:
        raise ValueError(f"Path not found in baseline: {vpath}")
    orig_row = matching.iloc[0].to_dict()
    
    row_res = dict(orig_row)
    row_res["verdict"] = res.get("verdict", "ERROR")
    row_res["score"] = res.get("score", 0.5)
    row_res["confidence"] = res.get("confidence", 0.0)
    row_res["confidence_level"] = res.get("confidence_level", "LOW")
    row_res["weight_profile"] = res.get("weight_profile", "none")
    row_res["disagreement_std"] = res.get("disagreement_std", 0.0)
    row_res["total_time_s"] = round(res.get("total_time_s", t_elapsed), 2)
    row_res["active_agents"] = "|".join(res.get("active_agents", []))
    row_res["skipped_agents"] = json.dumps(res.get("skipped_agents", {}))
    row_res["flags"] = "|".join(res.get("flags", []))
    row_res["error"] = res.get("error", "")

    agent_scores = res.get("agent_scores", {})
    agent_confs = res.get("agent_confidences", {})
    for ag in AGENTS:
        row_res[f"score__{ag}"] = agent_scores.get(ag, "")
        row_res[f"conf__{ag}"] = agent_confs.get(ag, "")

    meta_flat = flatten_metadata(res.get("agent_metadata", {}))
    row_res.update(meta_flat)
    return row_res

print("Collecting runs for candidates_ge2...")
active_rows_ge2 = {}
for p in candidates_ge2:
    active_rows_ge2[str(Path(p))] = run_and_format(p, baseline_df)
    print(f"  Done {Path(p).name}: v_score={active_rows_ge2[str(Path(p))]['score__visual']}, fused={active_rows_ge2[str(Path(p))]['score']}")

print("Collecting runs for candidates_1face...")
active_rows_1face = {}
for p in candidates_1face:
    active_rows_1face[str(Path(p))] = run_and_format(p, baseline_df)
    print(f"  Done {Path(p).name}: v_score={active_rows_1face[str(Path(p))]['score__visual']}, fused={active_rows_1face[str(Path(p))]['score']}")

# Save active rows to json for permanent reference
with open("diagnostics/candidate_active_rows.json", "w") as f:
    # convert dict
    all_dict = {k: v for k, v in {**active_rows_ge2, **active_rows_1face}.items()}
    json.dump(all_dict, f, indent=2)

print("Saved active candidate rows to diagnostics/candidate_active_rows.json")
