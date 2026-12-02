"""Isolated evaluation script for pretrained Deressa/GenConViT (ED + VAE).

Reproduces GenConViT's exact model architecture (`model/genconvit*.py`),
`decord` frame extraction, face-cropped 224x224 preprocessing (using
`mediapipe.solutions.face_detection` as a Windows-friendly drop-in replacement
for `dlib`/`face_recognition`), and `pred_vid` / `max_prediction_value` /
`real_or_fake` scoring from https://github.com/erprogs/GenConViT.

Uses the exact same 3-group manifest sampling (`real`, `sdfvd-fake`,
`synthforensics-fake`, default `seed=42`, `n_per_group=8`) as
`experiments/gend_test/test_gend_clip_facecrop.py` for side-by-side comparison.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from decord import VideoReader, cpu
from timm import create_model
from torchvision import transforms
from tqdm import tqdm

GROUPS: List[Tuple[str, str, Optional[str]]] = [
    ("real", "real", None),
    ("sdfvd-fake", "fake", "sdfvd"),
    ("synthforensics-fake", "fake", "synthforensics"),
]

# Exact config values from https://github.com/erprogs/GenConViT/blob/main/model/config.yaml
DEFAULT_CONFIG: Dict = {
    "model": {
        "backbone": "convnext_tiny",
        "embedder": "swin_tiny_patch4_window7_224",
        "latent_dims": 12544,
    },
    "batch_size": 32,
    "epoch": 1,
    "learning_rate": 0.0001,
    "weight_decay": 0.0001,
    "num_classes": 2,
    "img_size": 224,
    "min_val_loss": 10000,
}

DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Verbatim model definitions from https://github.com/erprogs/GenConViT
# (model/model_embedder.py, model/genconvit_ed.py, model/genconvit_vae.py, model/genconvit.py)
# ---------------------------------------------------------------------------


class HybridEmbed(nn.Module):
    """CNN Feature Map Embedding: extract feature map, flatten, project to embed_dim."""

    def __init__(self, backbone, img_size=224, patch_size=1, feature_size=None, in_chans=3, embed_dim=768):
        super().__init__()
        assert isinstance(backbone, nn.Module)
        img_size = (img_size, img_size)
        patch_size = (patch_size, patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.backbone = backbone
        if feature_size is None:
            with torch.no_grad():
                training = backbone.training
                if training:
                    backbone.eval()
                o = self.backbone(torch.zeros(1, in_chans, img_size[0], img_size[1]))
                if isinstance(o, (list, tuple)):
                    o = o[-1]
                feature_size = o.shape[-2:]
                feature_dim = o.shape[1]
                backbone.train(training)
        else:
            feature_size = (feature_size, feature_size)
            if hasattr(self.backbone, "feature_info"):
                feature_dim = self.backbone.feature_info.channels()[-1]
            else:
                feature_dim = self.backbone.num_features
        assert feature_size[0] % patch_size[0] == 0 and feature_size[1] % patch_size[1] == 0
        self.grid_size = (feature_size[0] // patch_size[0], feature_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(feature_dim, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.backbone(x)
        if isinstance(x, (list, tuple)):
            x = x[-1]
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class EDEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2), padding=0),
            nn.Conv2d(16, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2), padding=0),
            nn.Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2), padding=0),
            nn.Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            nn.Conv2d(128, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2), padding=0),
        )

    def forward(self, x):
        return self.features(x)


class EDDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=(2, 2), stride=(2, 2)),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=(2, 2), stride=(2, 2)),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=(2, 2), stride=(2, 2)),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, kernel_size=(2, 2), stride=(2, 2)),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 3, kernel_size=(2, 2), stride=(2, 2)),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.features(x)


class GenConViTED(nn.Module):
    def __init__(self, config, pretrained=True):
        super().__init__()
        self.encoder = EDEncoder()
        self.decoder = EDDecoder()
        self.backbone = timm.create_model(config["model"]["backbone"], pretrained=pretrained)
        self.embedder = timm.create_model(config["model"]["embedder"], pretrained=pretrained)
        self.backbone.patch_embed = HybridEmbed(self.embedder, img_size=config["img_size"], embed_dim=768)

        self.num_features = self.backbone.head.fc.out_features * 2
        self.fc = nn.Linear(self.num_features, self.num_features // 4)
        self.fc2 = nn.Linear(self.num_features // 4, 2)
        self.relu = nn.GELU()

    def forward(self, images):
        encimg = self.encoder(images)
        decimg = self.decoder(encimg)

        x1 = self.backbone(decimg)
        x2 = self.backbone(images)

        x = torch.cat((x1, x2), dim=1)
        x = self.fc2(self.relu(self.fc(self.relu(x))))
        return x


class VAEEncoder(nn.Module):
    def __init__(self, latent_dims=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(num_features=16),
            nn.LeakyReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(num_features=32),
            nn.LeakyReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(num_features=64),
            nn.LeakyReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(num_features=128),
            nn.LeakyReLU(),
        )

        self.latent_dims = latent_dims
        self.fc1 = nn.Linear(128 * 14 * 14, 256)
        self.fc2 = nn.Linear(256, 128)
        self.mu = nn.Linear(128 * 14 * 14, self.latent_dims)
        self.var = nn.Linear(128 * 14 * 14, self.latent_dims)

        self.kl = 0
        self.kl_weight = 0.5
        self.relu = nn.LeakyReLU()

    def reparameterize(self, x):
        std = torch.exp(0.5 * self.mu(x))
        eps = torch.randn_like(std)
        z = eps * std + self.mu(x)
        return z, std

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, start_dim=1)
        mu = self.mu(x)
        var = self.var(x)
        z, _ = self.reparameterize(x)
        self.kl = self.kl_weight * torch.mean(-0.5 * torch.sum(1 + var - mu**2 - var.exp(), dim=1), dim=0)
        return z


class VAEDecoder(nn.Module):
    def __init__(self, latent_dims=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2),
            nn.LeakyReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.LeakyReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2),
            nn.LeakyReLU(),
            nn.ConvTranspose2d(16, 3, kernel_size=2, stride=2),
            nn.LeakyReLU(),
        )
        self.latent_dims = latent_dims
        self.unflatten = nn.Unflatten(dim=1, unflattened_size=(256, 7, 7))

    def forward(self, x):
        x = self.unflatten(x)
        x = self.features(x)
        return x


class GenConViTVAE(nn.Module):
    def __init__(self, config, pretrained=True):
        super().__init__()
        self.latent_dims = config["model"]["latent_dims"]
        self.encoder = VAEEncoder(self.latent_dims)
        self.decoder = VAEDecoder(self.latent_dims)
        self.embedder = create_model(config["model"]["embedder"], pretrained=pretrained)
        self.convnext_backbone = create_model(
            config["model"]["backbone"],
            pretrained=pretrained,
            num_classes=1000,
            drop_path_rate=0,
            head_init_scale=1.0,
        )
        self.convnext_backbone.patch_embed = HybridEmbed(
            self.embedder, img_size=config["img_size"], embed_dim=768
        )
        self.num_feature = self.convnext_backbone.head.fc.out_features * 2

        self.fc = nn.Linear(self.num_feature, self.num_feature // 4)
        self.fc3 = nn.Linear(self.num_feature // 2, self.num_feature // 4)
        self.fc2 = nn.Linear(self.num_feature // 4, config["num_classes"])
        self.relu = nn.ReLU()
        self.resize = transforms.Resize((224, 224), antialias=True)

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)

        x1 = self.convnext_backbone(x)
        x2 = self.convnext_backbone(x_hat)
        x = torch.cat((x1, x2), dim=1)
        x = self.fc2(self.relu(self.fc(self.relu(x))))
        return x, self.resize(x_hat)


def _torch_load_cpu(path: Path):
    try:
        return torch.load(str(path), map_location=torch.device("cpu"), weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=torch.device("cpu"))


class GenConViT(nn.Module):
    def __init__(self, config, ed, vae, net, fp16, weight_dir: Path):
        super().__init__()
        self.net = net
        self.fp16 = fp16

        if self.net in ("ed", "genconvit"):
            ed_path = weight_dir / f"{ed}.pth"
            if not ed_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found: {ed_path}. Run download_weights.py first."
                )
            self.model_ed = GenConViTED(config, pretrained=False)
            checkpoint_ed = _torch_load_cpu(ed_path)
            self.model_ed.load_state_dict(checkpoint_ed.get("state_dict", checkpoint_ed))
            self.model_ed.eval()
            if self.fp16:
                self.model_ed.half()

        if self.net in ("vae", "genconvit"):
            vae_path = weight_dir / f"{vae}.pth"
            if not vae_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found: {vae_path}. Run download_weights.py first."
                )
            self.model_vae = GenConViTVAE(config, pretrained=False)
            checkpoint_vae = _torch_load_cpu(vae_path)
            self.model_vae.load_state_dict(checkpoint_vae.get("state_dict", checkpoint_vae))
            self.model_vae.eval()
            if self.fp16:
                self.model_vae.half()

    def forward(self, x):
        if self.net == "ed":
            return self.model_ed(x)
        if self.net == "vae":
            out, _ = self.model_vae(x)
            return out
        x1 = self.model_ed(x)
        x2, _ = self.model_vae(x)
        return torch.cat((x1, x2), dim=0)


# ---------------------------------------------------------------------------
# Upstream preprocessing & prediction functions (model/pred_func.py, dataset/loader.py)
# ---------------------------------------------------------------------------


def load_genconvit(
    config: Dict,
    net: str,
    ed_weight: str,
    vae_weight: str,
    fp16: bool,
    weight_dir: Path,
    device: torch.device,
) -> GenConViT:
    model = GenConViT(config, ed=ed_weight, vae=vae_weight, net=net, fp16=fp16, weight_dir=weight_dir)
    model.to(device)
    model.eval()
    if fp16:
        model.half()
    return model


def extract_frames(video_file: str, num_frames: int = 15) -> np.ndarray:
    vr = VideoReader(video_file, ctx=cpu(0))
    total_frames = len(vr)
    if total_frames == 0:
        return np.empty((0, 0, 0, 3), dtype=np.uint8)
    if num_frames == -1:
        indices = np.arange(total_frames).astype(int)
    else:
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    return vr.get_batch(indices).asnumpy()


def face_rec(frames: np.ndarray):
    """Detect and crop faces to 224x224 RGB using MediaPipe FaceDetection."""
    if len(frames) == 0:
        return [], 0
    temp_face = np.zeros((len(frames), 224, 224, 3), dtype=np.uint8)
    count = 0

    with mp.solutions.face_detection.FaceDetection(
        model_selection=1, min_detection_confidence=0.5
    ) as detector:
        for frame in tqdm(frames, total=len(frames), leave=False):
            h, w = frame.shape[:2]
            results = detector.process(frame)
            if not results.detections:
                continue

            for detection in results.detections:
                if count >= len(frames):
                    break
                rel_box = detection.location_data.relative_bounding_box
                left = max(0, int(round(rel_box.xmin * w)))
                top = max(0, int(round(rel_box.ymin * h)))
                right = min(w, int(round((rel_box.xmin + rel_box.width) * w)))
                bottom = min(h, int(round((rel_box.ymin + rel_box.height) * h)))
                if right <= left or bottom <= top:
                    continue

                face_image = frame[top:bottom, left:right]
                if face_image.size == 0:
                    continue
                face_image = cv2.resize(face_image, (224, 224), interpolation=cv2.INTER_AREA)
                temp_face[count] = face_image
                count += 1

    return ([], 0) if count == 0 else (temp_face[:count], count)


def preprocess_frame(frames: np.ndarray, device: torch.device) -> torch.Tensor:
    vid_norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    df_tensor = torch.tensor(frames, device=device).float()
    df_tensor = df_tensor.permute((0, 3, 1, 2))
    for i in range(len(df_tensor)):
        df_tensor[i] = vid_norm(df_tensor[i] / 255.0)
    return df_tensor


def max_prediction_value(y_pred: torch.Tensor) -> Tuple[int, float]:
    if y_pred.ndim == 1:
        y_pred = y_pred.unsqueeze(0)
    mean_val = torch.mean(y_pred, dim=0)
    return (
        int(torch.argmax(mean_val).item()),
        float(
            mean_val[0].item()
            if mean_val[0] > mean_val[1]
            else abs(1 - mean_val[1]).item()
        ),
    )


def real_or_fake(prediction: int) -> str:
    # Upstream GenConViT maps class 0 -> FAKE, class 1 -> REAL via XOR 1.
    return {0: "REAL", 1: "FAKE"}[prediction ^ 1]


def pred_vid(df: torch.Tensor, model: GenConViT) -> Tuple[int, float]:
    with torch.no_grad():
        return max_prediction_value(torch.sigmoid(model(df).squeeze()))


# ---------------------------------------------------------------------------
# Three-group sampling & evaluation harness (matching test_gend_clip_facecrop.py)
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


def sample_three_groups(manifest_path: Path, n_per_group: int, seed: int) -> pd.DataFrame:
    """Sample real, sdfvd fake, and synthforensics fake videos identically to GenD test."""
    if n_per_group <= 0:
        raise ValueError(f"--n_per_group must be > 0, got {n_per_group}")

    df = pd.read_csv(manifest_path)
    required_cols = {"path", "label", "source"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Manifest {manifest_path} is missing columns: {sorted(missing)}")

    df = df.copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["source"] = df["source"].fillna("").astype(str).str.strip().str.lower()
    if "generator" in df.columns:
        df["generator"] = df["generator"].fillna("").astype(str).str.strip()
    else:
        df["generator"] = ""

    sampled_parts = []
    for group_name, target_label, target_source in GROUPS:
        mask = df["label"] == target_label
        if target_source is not None:
            mask = mask & (df["source"] == target_source)
        subset = df[mask]
        take = min(n_per_group, len(subset))
        if take == 0:
            print(f"[WARN] Group '{group_name}': 0 matching videos found.")
            continue
        if take < n_per_group:
            print(f"[INFO] Group '{group_name}': requested {n_per_group}, using all {take} available.")
        else:
            print(f"[INFO] Group '{group_name}': sampled {take} of {len(subset)} available.")
        chosen = subset.sample(n=take, random_state=seed).copy()
        chosen["_group"] = group_name
        sampled_parts.append(chosen)

    if not sampled_parts:
        raise ValueError(f"No videos matched any group in {manifest_path}")

    return pd.concat(sampled_parts, ignore_index=True)


def print_group_summaries(out_df: pd.DataFrame) -> None:
    """Print one breakdown table and summary per sampled group."""
    display_cols = [
        "path",
        "source",
        "generator",
        "true_label",
        "genconvit_score",
        "genconvit_verdict",
    ]
    for group_name, _, _ in GROUPS:
        sub = out_df[out_df["_group"] == group_name]
        print(f"\n=== Group: {group_name} (n={len(sub)}) ===")
        if sub.empty:
            print("(no rows)")
            continue
        print(sub[display_cols].to_string(index=False))

        scored = sub[sub["genconvit_verdict"] != "no_face_detected"]
        n_no_face = int((sub["genconvit_verdict"] == "no_face_detected").sum())
        if scored.empty:
            print(f"Summary [{group_name}]: 0/{len(sub)} scored ({n_no_face} no_face_detected)")
            continue

        mean_score = float(scored["genconvit_score"].mean())
        correct = int((scored["true_label"] == scored["genconvit_verdict"]).sum())
        n_scored = len(scored)
        acc = correct / n_scored * 100.0
        metric_name = "specificity (real match)" if group_name == "real" else "accuracy"
        print(
            f"Summary [{group_name}]: {metric_name}={correct}/{n_scored} ({acc:.1f}%), "
            f"mean_score={mean_score:.4f}, no_face_detected={n_no_face}/{len(sub)}"
        )


def parse_args() -> argparse.Namespace:
    default_weight_dir = Path(__file__).resolve().parent / "weight"
    parser = argparse.ArgumentParser(
        description="Isolated 3-group spot-check for Deressa/GenConViT (ED + VAE)."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("eval_data/manifest_test.csv"),
        help="Path to manifest CSV with 'path', 'label', and 'source' columns.",
    )
    parser.add_argument(
        "--n_per_group",
        type=int,
        default=8,
        help="Number of videos to sample per group (real, sdfvd fake, synthforensics fake).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/genconvit_test/genconvit_results.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed matching test_gend_clip_facecrop.py (default: 42).",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=15,
        help="Frames per video, matching prediction.py default (default: 15).",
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
    manifest_path = args.manifest
    if not manifest_path.exists():
        backend_relative = Path(__file__).resolve().parents[2] / manifest_path
        if backend_relative.exists():
            manifest_path = backend_relative
        else:
            raise FileNotFoundError(f"Manifest not found: {args.manifest}")

    sampled_df = sample_three_groups(manifest_path, n_per_group=args.n_per_group, seed=args.seed)

    device = DEFAULT_DEVICE
    print(f"Loading GenConViT (net={args.net}, fp16={args.fp16}) on device={device} ...")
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
    for _, row in sampled_df.iterrows():
        raw_path = str(row["path"])
        source = str(row["source"])
        generator = str(row["generator"])
        true_label = str(row["label"])
        group_name = str(row["_group"])

        video_path = resolve_video_path(raw_path, manifest_path)
        frames = extract_frames(str(video_path), num_frames=args.num_frames)
        faces, count = face_rec(frames)

        if count == 0:
            print(f"  [no_face_detected] {raw_path}: 0 faces detected in {len(frames)} frames")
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
                "_group": group_name,
                "path": raw_path,
                "source": source,
                "generator": generator,
                "true_label": true_label,
                "genconvit_score": genconvit_score,
                "genconvit_verdict": genconvit_verdict,
            }
        )

    out_df = pd.DataFrame(rows)
    csv_cols = [
        "path",
        "source",
        "generator",
        "true_label",
        "genconvit_score",
        "genconvit_verdict",
    ]
    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df[csv_cols].to_csv(out_path, index=False)

    print_group_summaries(out_df)
    print(f"\nSaved results to: {out_path}")


if __name__ == "__main__":
    main()
