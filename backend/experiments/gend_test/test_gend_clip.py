"""Isolated spot-check script for yermandy/GenD_CLIP_L_14 on sampled videos.

Completely standalone from the production pipeline (agents/, configs/, evaluation/).
The GenD, GenDConfig, CLIPEncoder, and LinearProbe classes below are reproduced
verbatim from upstream `yermandy/GenD_CLIP_L_14/modeling_gend.py` (and
`yermandy/GenD/src/hf/modeling_gend.py`), because `GenD` is a custom
PreTrainedModel not built into `transformers` and `config.json` has no `auto_map`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import PretrainedConfig, PreTrainedModel

MODEL_ID = "yermandy/GenD_CLIP_L_14"


# ---------------------------------------------------------------------------
# Verbatim model definition from:
#   https://huggingface.co/yermandy/GenD_CLIP_L_14/raw/main/modeling_gend.py
#   https://github.com/yermandy/GenD/blob/main/src/hf/modeling_gend.py
# ---------------------------------------------------------------------------


class LinearProbe(nn.Module):
    def __init__(self, input_dim, num_classes, normalize_inputs=False):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)
        self.normalize_inputs = normalize_inputs

    def forward(self, x: torch.Tensor, **kwargs):
        if self.normalize_inputs:
            x = F.normalize(x, p=2, dim=1)

        return self.linear(x)


class CLIPEncoder(nn.Module):
    def __init__(self, model_name="openai/clip-vit-large-patch14"):
        super().__init__()

        from transformers import CLIPModel, CLIPProcessor

        try:
            self._preprocess = CLIPProcessor.from_pretrained(model_name)
        except Exception:
            self._preprocess = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")

        clip: CLIPModel = CLIPModel.from_pretrained(model_name)

        # take vision model from CLIP, maps image to vision_embed_dim
        self.vision_model = clip.vision_model

        self.model_name = model_name

        self.features_dim = self.vision_model.config.hidden_size

        # take visual_projection, maps vision_embed_dim to projection_dim
        self.visual_projection = clip.visual_projection

    def preprocess(self, image: Image) -> torch.Tensor:
        return self._preprocess(images=image, return_tensors="pt")["pixel_values"][0]

    def forward(self, preprocessed_images: torch.Tensor) -> torch.Tensor:
        return self.vision_model(preprocessed_images).pooler_output

    def get_features_dim(self):
        return self.features_dim


class GenDConfig(PretrainedConfig):
    model_type = "GenD"

    def __init__(self, backbone: str = "openai/clip-vit-large-patch14", head: str = "linear", **kwargs):
        super().__init__(**kwargs)
        self.backbone = backbone
        self.head = head


class GenD(PreTrainedModel):
    config_class = GenDConfig

    def __init__(self, config):
        super().__init__(config)

        self.head = config.head
        self.backbone = config.backbone
        self.config = config

        self._init_feature_extractor()
        self._init_head()

    def _init_feature_extractor(self):
        backbone = self.backbone
        backbone_lowercase = backbone.lower()

        if "clip" in backbone_lowercase:
            self.feature_extractor = CLIPEncoder(backbone)
        else:
            raise ValueError(f"Unsupported backbone for this script: {backbone}")

    def _init_head(self):
        features_dim = self.feature_extractor.get_features_dim()

        match self.head:
            case "linear":
                self.model = LinearProbe(features_dim, 2)

            case "LinearNorm":
                self.model = LinearProbe(features_dim, 2, True)

            case _:
                raise ValueError(f"Unknown head: {self.head}")

    def forward(self, inputs: torch.Tensor):
        features = self.feature_extractor(inputs)
        outputs = self.model.forward(features)
        return outputs


# ---------------------------------------------------------------------------
# Video sampling, frame extraction, and inference
# ---------------------------------------------------------------------------


def resolve_video_path(raw_path: str, manifest_path: Path) -> Path:
    """Resolve a manifest video path across backend/, manifest dir, or CWD."""
    rel = Path(str(raw_path).replace("\\", "/"))
    if rel.is_absolute():
        return rel

    backend_root = Path(__file__).resolve().parents[2]
    candidates = [
        Path.cwd() / rel,
        manifest_path.resolve().parent.parent / rel,
        manifest_path.resolve().parent / rel,
        backend_root / rel,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return manifest_path.resolve().parent.parent / rel


def sample_manifest(manifest_path: Path, n_per_class: int, seed: int) -> pd.DataFrame:
    """Sample up to `n_per_class` real and `n_per_class` fake rows deterministically."""
    if n_per_class <= 0:
        raise ValueError(f"--n_per_class must be > 0, got {n_per_class}")

    df = pd.read_csv(manifest_path)
    if "path" not in df.columns or "label" not in df.columns:
        raise ValueError(f"Manifest {manifest_path} must contain 'path' and 'label' columns.")

    df = df.copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    sampled_parts = []
    for cls in ("real", "fake"):
        subset = df[df["label"] == cls]
        if subset.empty:
            raise ValueError(f"No rows with label='{cls}' found in {manifest_path}")
        take = min(n_per_class, len(subset))
        if take < n_per_class:
            print(f"[WARN] Requested {n_per_class} '{cls}' videos, only {len(subset)} available.")
        sampled_parts.append(subset.sample(n=take, random_state=seed))

    return pd.concat(sampled_parts, ignore_index=True)


def extract_uniform_frames(video_path: Path, num_frames: int = 16) -> List[Image.Image]:
    """Extract `num_frames` uniformly spaced full RGB PIL frames using OpenCV."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    frames: List[Image.Image] = []
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames > 0:
            indices = np.linspace(0, total_frames - 1, num=num_frames, dtype=int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame_bgr = cap.read()
                if ok and frame_bgr is not None:
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    frames.append(Image.fromarray(frame_rgb))

        # Fallback to sequential scan if indexed seeking returned fewer frames
        if len(frames) == 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            all_rgb: List[Image.Image] = []
            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                all_rgb.append(Image.fromarray(frame_rgb))
            if not all_rgb:
                raise RuntimeError(f"Decoded 0 frames from video: {video_path}")
            pick = np.linspace(0, len(all_rgb) - 1, num=num_frames, dtype=int)
            frames = [all_rgb[int(i)] for i in pick]
    finally:
        cap.release()

    return frames


@torch.no_grad()
def score_video(
    model: GenD,
    video_path: Path,
    device: torch.device,
    num_frames: int = 16,
) -> float:
    """Compute mean per-frame fake probability P(fake) across uniformly sampled frames."""
    pil_frames = extract_uniform_frames(video_path, num_frames=num_frames)
    tensors = torch.stack([model.feature_extractor.preprocess(img) for img in pil_frames]).to(device)
    logits = model(tensors)
    probs = logits.softmax(dim=-1)
    # Class index 1 corresponds to fake in upstream yermandy/GenD (app/run.py: p_fake = probs[1]).
    p_fake = probs[:, 1]
    return float(p_fake.mean().item())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Isolated spot-check for yermandy/GenD_CLIP_L_14 on sampled manifest videos."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("eval_data/manifest_test.csv"),
        help="Path to manifest CSV with 'path' and 'label' columns.",
    )
    parser.add_argument(
        "--n_per_class",
        type=int,
        default=5,
        help="Number of real and fake videos to sample (default: 5).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/gend_test/gend_spotcheck.csv"),
        help="Output CSV path (columns: path, true_label, gend_score, gend_verdict).",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=16,
        help="Uniformly spaced frames per video (default: 16).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible class-balanced sampling (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest
    if not manifest_path.exists():
        backend_relative = Path(__file__).resolve().parents[2] / manifest_path
        if backend_relative.exists():
            manifest_path = backend_relative
        else:
            raise FileNotFoundError(f"Manifest not found: {args.manifest}")

    sampled_df = sample_manifest(manifest_path, n_per_class=args.n_per_class, seed=args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {MODEL_ID} on device={device} ...")
    model = GenD.from_pretrained(MODEL_ID)
    model.eval()
    model.to(device)

    rows = []
    for _, row in sampled_df.iterrows():
        raw_path = str(row["path"])
        true_label = str(row["label"])
        video_path = resolve_video_path(raw_path, manifest_path)
        gend_score = score_video(model, video_path, device=device, num_frames=args.num_frames)
        gend_verdict = "fake" if gend_score >= 0.5 else "real"
        rows.append(
            {
                "path": raw_path,
                "true_label": true_label,
                "gend_score": round(gend_score, 6),
                "gend_verdict": gend_verdict,
            }
        )

    out_df = pd.DataFrame(rows, columns=["path", "true_label", "gend_score", "gend_verdict"])
    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    print("\n=== GenD_CLIP_L_14 Sample Results ===")
    print(out_df.to_string(index=False))

    correct = int((out_df["true_label"] == out_df["gend_verdict"]).sum())
    total = len(out_df)
    acc = (correct / total * 100.0) if total else 0.0
    print(f"\nSample accuracy: {correct}/{total} ({acc:.1f}%)")
    print(f"Saved results to: {out_path}")


if __name__ == "__main__":
    main()
