"""Full 154-video tune-set evaluation for yermandy/GenD_CLIP_L_14 (face-cropped).

Processes EVERY row in eval_data/manifest_tune.csv without sampling, reusing the
exact model-loading, RetinaFace + 5-point landmark alignment preprocessing, and
frame-averaging logic from `test_gend_clip_facecrop.py`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from test_gend_clip_facecrop import (  # noqa: E402
    MODEL_ID,
    GenD,
    prepare_retinaface_model,
    print_group_summaries,
    resolve_video_path,
    score_video_facecrop,
)

CSV_COLS = [
    "path",
    "source",
    "generator",
    "true_label",
    "gend_score",
    "gend_verdict",
    "frames_used",
    "frames_skipped_no_face",
]


def _resolve_manifest(manifest_arg: Path) -> Path:
    if manifest_arg.exists():
        return manifest_arg
    backend_relative = Path(__file__).resolve().parents[2] / manifest_arg
    if backend_relative.exists():
        return backend_relative
    raise FileNotFoundError(f"Manifest not found: {manifest_arg}")


def _resolve_out_path(out_arg: Path) -> Path:
    if out_arg.is_absolute():
        return out_arg
    backend_root = Path(__file__).resolve().parents[2]
    if Path.cwd() == backend_root or not (Path.cwd() / "backend").exists():
        return out_arg
    return backend_root / out_arg


def _assign_group(true_label: str, source: str) -> str:
    if true_label == "real":
        return "real"
    if source == "sdfvd":
        return "sdfvd-fake"
    if source == "synthforensics":
        return "synthforensics-fake"
    return f"{source}-{true_label}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tune-set manifest evaluation for face-cropped yermandy/GenD_CLIP_L_14."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("eval_data/manifest_tune.csv"),
        help="Path to manifest CSV (default: eval_data/manifest_tune.csv).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/gend_test/gend_tune_results.csv"),
        help="Output CSV path (default: experiments/gend_test/gend_tune_results.csv).",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=16,
        help="Uniformly spaced frames per video (default: 16).",
    )
    parser.add_argument(
        "--det_thres",
        type=float,
        default=0.1,
        help="RetinaFace detection threshold matching GenD README (default: 0.1).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.3,
        help="Face alignment scale factor matching GenD README (default: 1.3).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = _resolve_manifest(args.manifest)
    out_path = _resolve_out_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_path).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["source"] = df["source"].fillna("").astype(str).str.strip().str.lower()
    df["generator"] = (
        df["generator"].fillna("").astype(str).str.strip()
        if "generator" in df.columns
        else ""
    )

    total = len(df)
    print(f"Loaded {total} videos from {manifest_path}", flush=True)
    print(f"Preparing RetinaFace detector (det_thres={args.det_thres}, scale={args.scale}) ...", flush=True)
    detector = prepare_retinaface_model(det_thres=args.det_thres, nms_thresh=0.4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {MODEL_ID} on device={device} ...", flush=True)
    model = GenD.from_pretrained(MODEL_ID)
    model.eval()
    model.to(device)

    rows = []
    start_ts = time.perf_counter()
    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        raw_path = str(row["path"])
        source = str(row["source"])
        generator = str(row["generator"])
        true_label = str(row["label"])

        video_path = resolve_video_path(raw_path, manifest_path)
        gend_score, gend_verdict, frames_used, frames_skipped = score_video_facecrop(
            model=model,
            detector=detector,
            video_path=video_path,
            raw_path=raw_path,
            device=device,
            num_frames=args.num_frames,
            scale=args.scale,
        )
        rows.append(
            {
                "_group": _assign_group(true_label, source),
                "path": raw_path,
                "source": source,
                "generator": generator,
                "true_label": true_label,
                "gend_score": gend_score if gend_score is not None else np.nan,
                "gend_verdict": gend_verdict,
                "frames_used": frames_used,
                "frames_skipped_no_face": frames_skipped,
            }
        )

        elapsed = time.perf_counter() - start_ts
        eta_min = ((elapsed / idx) * (total - idx)) / 60.0
        score_str = f"{gend_score:.4f}" if gend_score is not None else "NaN"
        print(
            f"[{idx}/{total}] {raw_path} -> score={score_str}, verdict={gend_verdict}, "
            f"frames={frames_used}/{frames_used + frames_skipped} | ETA {eta_min:.1f}m",
            flush=True,
        )

        # Checkpoint every 10 videos so long CPU runs are resilient to interruption.
        if idx % 10 == 0:
            pd.DataFrame(rows)[CSV_COLS].to_csv(out_path, index=False)

    out_df = pd.DataFrame(rows)
    out_df[CSV_COLS].to_csv(out_path, index=False)

    print_group_summaries(out_df)
    print(f"\nSaved tune-set GenD results ({len(out_df)} videos) to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
