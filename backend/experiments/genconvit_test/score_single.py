"""Thin CLI wrapper that prints ONLY the float genconvit_score for one video.

Reuses model loading, decord frame extraction, MediaPipe face cropping, and
scoring from `test_genconvit.py` unchanged. Logs go to stderr so stdout
contains strictly the scalar float score.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _THIS_DIR.parents[1]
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
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score a single video with GenConViT.")
    parser.add_argument("video_path", type=str, help="Path to video file.")
    parser.add_argument("--num_frames", type=int, default=15)
    parser.add_argument("--net", type=str, default="genconvit", choices=["genconvit", "ed", "vae"])
    parser.add_argument("--weight_dir", type=Path, default=_THIS_DIR / "weight")
    parser.add_argument("--fp16", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    video_path = Path(args.video_path)
    if not video_path.exists():
        candidate = _BACKEND_DIR / args.video_path
        if candidate.exists():
            video_path = candidate
        else:
            print(f"Video file not found: {args.video_path}", file=sys.stderr)
            sys.exit(1)

    with contextlib.redirect_stdout(sys.stderr):
        model = load_genconvit(
            config=DEFAULT_CONFIG,
            net=args.net,
            ed_weight="genconvit_ed_inference",
            vae_weight="genconvit_vae_inference",
            fp16=args.fp16,
            weight_dir=args.weight_dir,
            device=DEFAULT_DEVICE,
        )
        frames = extract_frames(str(video_path), num_frames=args.num_frames)
        faces, count = face_rec(frames)
        if count == 0:
            print(f"No usable face detected in video: {video_path}", file=sys.stderr)
            sys.exit(2)

        df_tensor = preprocess_frame(faces, device=DEFAULT_DEVICE)
        if args.fp16:
            df_tensor = df_tensor.half()
        _, y_val = pred_vid(df_tensor, model)

    print(f"{float(y_val):.6f}")


if __name__ == "__main__":
    main()
