"""Thin CLI wrapper that prints ONLY the float gend_score for one video.

Reuses model loading, RetinaFace + alignment preprocessing, and frame-averaging
logic from `test_gend_clip_facecrop.py` unchanged. Logs and skips go to stderr
so stdout contains strictly the scalar float score.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

import torch

_THIS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _THIS_DIR.parents[1]
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from test_gend_clip_facecrop import (  # noqa: E402
    MODEL_ID,
    GenD,
    prepare_retinaface_model,
    score_video_facecrop,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score a single video with GenD_CLIP_L_14.")
    parser.add_argument("video_path", type=str, help="Path to video file.")
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--det_thres", type=float, default=0.1)
    parser.add_argument("--scale", type=float, default=1.3)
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
        detector = prepare_retinaface_model(det_thres=args.det_thres, nms_thresh=0.4)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = GenD.from_pretrained(MODEL_ID)
        model.eval()
        model.to(device)
        gend_score, gend_verdict, _, _ = score_video_facecrop(
            model=model,
            detector=detector,
            video_path=video_path,
            raw_path=str(video_path),
            device=device,
            num_frames=args.num_frames,
            scale=args.scale,
        )

    if gend_score is None or gend_verdict == "no_face_detected":
        print(f"No usable face detected in video: {video_path}", file=sys.stderr)
        sys.exit(2)

    print(f"{float(gend_score):.6f}")


if __name__ == "__main__":
    main()
