import os
import sys
import json
import subprocess
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

# Load baseline 0.20
df_baseline = pd.read_csv("eval_results/results_cutoff_020.csv")

with open("diagnostics/candidate_active_rows.json", "r") as f:
    active_rows = json.load(f)

# Normalize keys in active_rows
active_rows_norm = {str(Path(k)): v for k, v in active_rows.items()}

# Helper to build dataframe with specific active replacements
def build_df(active_paths):
    df_new = df_baseline.copy()
    norm_active_set = {str(Path(p)) for p in active_paths}
    for idx, row in df_new.iterrows():
        p_norm = str(Path(row["path"]))
        if p_norm in norm_active_set:
            replacement = active_rows_norm[p_norm]
            for col, val in replacement.items():
                if col in df_new.columns:
                    df_new.at[idx, col] = val
    return df_new

paths_015 = [
    "eval_data/fake/sdfvd/vs24.mp4",
    "eval_data/fake/sdfvd/vs45.mp4",
    "eval_data/fake/sdfvd/vs43.mp4",
    "eval_data/real/sdfvd/v7.mp4",
]

paths_010 = paths_015 + [
    "eval_data/real/sdfvd/v51.mp4",
]

paths_005_ge2 = paths_010 # with valid_faces >= 2

paths_005_1face = paths_010 + [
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

variants = [
    ("0.20", [], "eval_results/results_cutoff_020.csv", "eval_results/report_cutoff_020.md"),
    ("0.15", paths_015, "eval_results/results_cutoff_015.csv", "eval_results/report_cutoff_015.md"),
    ("0.10", paths_010, "eval_results/results_cutoff_010.csv", "eval_results/report_cutoff_010.md"),
    ("0.05", paths_005_ge2, "eval_results/results_cutoff_005.csv", "eval_results/report_cutoff_005.md"),
    ("0.05 (1-face)", paths_005_1face, "eval_results/results_cutoff_005_1face.csv", "eval_results/report_cutoff_005_1face.md"),
]

for label, paths, csv_path, rep_path in variants:
    df_var = build_df(paths)
    df_var.to_csv(csv_path, index=False)
    # Run analyze.py
    cmd = [
        sys.executable,
        "evaluation/analyze.py",
        "--results", csv_path,
        "--manifest", "eval_data/manifest.csv",
        "--out", rep_path
    ]
    subprocess.run(cmd, check=True)
    print(f"Generated {csv_path} and {rep_path}")

print("\n--- ALL VARIANTS GENERATED SUCCESSFULLY ---")
