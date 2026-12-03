"""Full 154-video tune-set evaluation for Deressa/GenConViT (ED + VAE, MediaPipe).

Processes EVERY row in eval_data/manifest_tune.csv without sampling, reusing the
exact model-loading, `decord` frame extraction, MediaPipe face-cropping, and
`pred_vid` / `real_or_fake` scoring logic from `test_genconvit.py`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from test_genconvit import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_DEVICE,
    extract_frames,
    face_rec,
    load_genconvit,
    pred_vid,
    preprocess_frame,
    print_group_summaries,
    real_or_fake,
    resolve_video_path,
)

CSV_COLS = [
    "path",
    "source",
    "generator",
    "true_label",
    "genconvit_score",
    "genconvit_verdict",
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
    default_weight_dir = _THIS_DIR / "weight"
    parser = argparse.ArgumentParser(
        description="Tune-set manifest evaluation for Deressa/GenConViT (ED + VAE)."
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
        default=Path("experiments/genconvit_test/genconvit_tune_results.csv"),
        help="Output CSV path (default: experiments/genconvit_test/genconvit_tune_results.csv).",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=15,
        help="Frames per video matching prediction.py default (default: 15).",
    )
    parser.add_argument(
        "--net",
        type=str,
        default="genconvit",
        choices=["genconvit", "ed", "vae"],
        help="Variant to run: combined ED+VAE ('genconvit', default), 'ed', or 'vae'.",
    )
    parser.add_argument(
        "--weight_dir",
        type=Path,
        default=default_weight_dir,
        help=f"Directory containing genconvit_*.pth files (default: {default_weight_dir}).",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Run half-precision inference (matching prediction.py --fp16).",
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

    device = DEFAULT_DEVICE
    print(f"Loading GenConViT (net={args.net}, fp16={args.fp16}) on device={device} ...", flush=True)
    model = load_genconvit(
        config=DEFAULT_CONFIG,
        net=args.net,
        ed_weight="genconvit_ed_inference",
        vae_weight="genconvit_vae_inference",
        fp16=args.fp16,
        weight_dir=args.weight_dir,
        device=device,
    )

    rows = []
    start_ts = time.perf_counter()
    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        raw_path = str(row["path"])
        source = str(row["source"])
        generator = str(row["generator"])
        true_label = str(row["label"])

        video_path = resolve_video_path(raw_path, manifest_path)
        frames = extract_frames(str(video_path), num_frames=args.num_frames)
        faces, count = face_rec(frames)

        if count == 0:
            genconvit_score = np.nan
            genconvit_verdict = "no_face_detected"
        else:
            df_tensor = preprocess_frame(faces, device=device)
            if args.fp16:
                df_tensor = df_tensor.half()
            y, y_val = pred_vid(df_tensor, model)
            genconvit_score = round(float(y_val), 6)
            genconvit_verdict = real_or_fake(y).lower()

        rows.append(
            {
                "_group": _assign_group(true_label, source),
                "path": raw_path,
                "source": source,
                "generator": generator,
                "true_label": true_label,
                "genconvit_score": genconvit_score,
                "genconvit_verdict": genconvit_verdict,
            }
        )

        elapsed = time.perf_counter() - start_ts
        eta_min = ((elapsed / idx) * (total - idx)) / 60.0
        score_str = f"{genconvit_score:.4f}" if not np.isnan(genconvit_score) else "NaN"
        print(
            f"[{idx}/{total}] {raw_path} -> score={score_str}, verdict={genconvit_verdict}, "
            f"faces={count}/{len(frames)} | ETA {eta_min:.1f}m",
            flush=True,
        )

        # Checkpoint every 10 videos so long CPU runs are resilient to interruption.
        if idx % 10 == 0:
            pd.DataFrame(rows)[CSV_COLS].to_csv(out_path, index=False)

    out_df = pd.DataFrame(rows)
    out_df[CSV_COLS].to_csv(out_path, index=False)

    print_group_summaries(out_df)
    print(f"\nSaved tune-set GenConViT results ({len(out_df)} videos) to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
