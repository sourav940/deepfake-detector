import argparse
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.pipeline import DeepfakePipeline

BASE_COLUMNS = [
    "path", "label", "source", "generator",
    "verdict", "score", "confidence", "confidence_level",
    "weight_profile", "disagreement_std", "total_time_s",
    "active_agents", "skipped_agents", "flags", "error",
    # 5 agent scores & confidences
    "score__visual", "conf__visual",
    "score__temporal", "conf__temporal",
    "score__frequency", "conf__frequency",
    "score__audio", "conf__audio",
    "score__universal", "conf__universal",
]

AGENTS = ["visual", "temporal", "frequency", "audio", "universal"]

def parse_args():
    parser = argparse.ArgumentParser(description="Run batch deepfake evaluation")
    parser.add_argument("--manifest", type=str, default="eval_data/manifest.csv",
                        help="Path to manifest CSV")
    parser.add_argument("--out", type=str, default="eval_results/results.csv",
                        help="Path to results CSV")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of videos to evaluate (for sanity checks)")
    return parser.parse_args()

def flatten_metadata(meta_dict: Dict[str, Any]) -> Dict[str, Any]:
    flat = {}
    for agent_name, agent_meta in meta_dict.items():
        if not isinstance(agent_meta, dict):
            continue
        for k, v in agent_meta.items():
            # Skip lists / arrays (like timeline arrays)
            if isinstance(v, (list, tuple, dict)):
                continue
            if isinstance(v, (int, float, bool)) or v is None:
                flat[f"meta__{agent_name}__{k}"] = v
    return flat

def format_eta(seconds: float) -> str:
    if seconds < 0 or seconds > 360000:
        return "--:--"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m:02d}m{s:02d}s"

class ResultsWriter:
    def __init__(self, out_path: str):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.headers: List[str] = list(BASE_COLUMNS)
        self.rows: List[Dict[str, Any]] = []
        self._load_existing()

    def _load_existing(self):
        if not self.out_path.exists() or os.path.getsize(self.out_path) == 0:
            return
        try:
            with open(self.out_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames:
                    for col in reader.fieldnames:
                        if col not in self.headers:
                            self.headers.append(col)
                    for row in reader:
                        self.rows.append(row)
        except Exception as e:
            print(f"Warning: could not read existing {self.out_path}: {e}")

    def get_completed_paths(self) -> set[str]:
        return {r["path"] for r in self.rows if "path" in r}

    def append_row(self, row_dict: Dict[str, Any]):
        new_cols = [k for k in row_dict.keys() if k not in self.headers]
        if new_cols:
            self.headers.extend(new_cols)
            # Rewrite file with updated header
            self.rows.append(row_dict)
            with open(self.out_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.headers, extrasaction="ignore")
                writer.writeheader()
                for r in self.rows:
                    writer.writerow(r)
                f.flush()
                os.fsync(f.fileno())
        else:
            self.rows.append(row_dict)
            # If file does not exist, write header
            file_exists = self.out_path.exists() and os.path.getsize(self.out_path) > 0
            with open(self.out_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.headers, extrasaction="ignore")
                if not file_exists:
                    writer.writeheader()
                writer.writerow(row_dict)
                f.flush()
                os.fsync(f.fileno())

def main():
    args = parse_args()
    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"Error: manifest not found at {manifest_path}")
        sys.exit(1)

    # Read manifest
    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        manifest_rows = list(reader)

    if args.limit:
        manifest_rows = manifest_rows[: args.limit]

    total_tasks = len(manifest_rows)
    print(f"Loaded {total_tasks} items to evaluate from {manifest_path}")

    writer = ResultsWriter(args.out)
    completed_paths = writer.get_completed_paths()
    print(f"Found {len(completed_paths)} already completed items in {args.out}")

    pipeline = DeepfakePipeline()
    start_time = time.perf_counter()
    processed_in_session = 0

    for idx, item in enumerate(manifest_rows, 1):
        video_path = item["path"]
        if video_path in completed_paths:
            print(f"[{idx}/{total_tasks}] SKIP (already done): {os.path.basename(video_path)}")
            continue

        t_video_start = time.perf_counter()
        row_res: Dict[str, Any] = {
            "path": video_path,
            "label": item.get("label", "unknown"),
            "source": item.get("source", "unknown"),
            "generator": item.get("generator", "none"),
        }

        try:
            res = pipeline.run(video_path)
            t_elapsed = time.perf_counter() - t_video_start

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

            # Agent scores & confidences
            agent_scores = res.get("agent_scores", {})
            agent_confs = res.get("agent_confidences", {})
            for ag in AGENTS:
                row_res[f"score__{ag}"] = agent_scores.get(ag, "")
                row_res[f"conf__{ag}"] = agent_confs.get(ag, "")

            # Flatten metadata
            meta_flat = flatten_metadata(res.get("agent_metadata", {}))
            row_res.update(meta_flat)

        except Exception as exc:
            t_elapsed = time.perf_counter() - t_video_start
            print(f"  [ERROR] Exception on {video_path}: {exc}")
            row_res["verdict"] = "ERROR"
            row_res["score"] = 0.5
            row_res["confidence"] = 0.0
            row_res["confidence_level"] = "LOW"
            row_res["weight_profile"] = "none"
            row_res["disagreement_std"] = 0.0
            row_res["total_time_s"] = round(t_elapsed, 2)
            row_res["active_agents"] = ""
            row_res["skipped_agents"] = "{}"
            row_res["flags"] = "pipeline_exception"
            row_res["error"] = str(exc)
            for ag in AGENTS:
                row_res[f"score__{ag}"] = ""
                row_res[f"conf__{ag}"] = ""

        writer.append_row(row_res)
        processed_in_session += 1
        gc.collect()

        # Timing and ETA
        elapsed_total = time.perf_counter() - start_time
        avg_time = elapsed_total / processed_in_session
        remaining = total_tasks - idx
        eta = avg_time * remaining

        score_disp = f"{row_res['score']:.4f}" if isinstance(row_res['score'], (int, float)) else str(row_res['score'])
        print(f"[{idx}/{total_tasks}] {os.path.basename(video_path):28s} | {row_res['verdict']:10s} | score={score_disp} | {row_res['total_time_s']:5.1f}s | ETA: {format_eta(eta)}")

    print(f"\nEvaluation complete! Results saved in {args.out}")

if __name__ == "__main__":
    main()
