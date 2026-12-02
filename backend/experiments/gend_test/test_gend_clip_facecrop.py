"""Isolated face-cropped spot-check for yermandy/GenD_CLIP_L_14 across three groups.

Samples three distinct groups from manifest_test.csv (real, sdfvd fake, and
synthforensics fake), runs GenD's exact RetinaFace (det_10g.onnx) + 5-point
landmark similarity-transform face alignment (det_thres=0.1, scale=1.3,
target_size=None) from upstream `detector.py` and `src/retinaface.py`, and
scores only frames with a detected face via `test_gend_clip.GenD`.

Completely standalone from agents/, configs/, evaluation/, and venv312.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime
import pandas as pd
import torch
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

# Reuse the exact model class, HF ID, and path resolver from test_gend_clip.py verbatim.
from test_gend_clip import MODEL_ID, GenD, resolve_video_path  # noqa: E402

RETINAFACE_ONNX_URL = (
    "https://huggingface.co/datasets/theanhntp/Liblib/resolve/"
    "ae4357741af379482690fe3e0f2fa6fd32ba33b4/insightface/models/buffalo_l/det_10g.onnx"
)

GROUPS: List[Tuple[str, str, Optional[str]]] = [
    ("real", "real", None),
    ("sdfvd-fake", "fake", "sdfvd"),
    ("synthforensics-fake", "fake", "synthforensics"),
]


# ---------------------------------------------------------------------------
# Upstream RetinaFace + face alignment from:
#   https://github.com/yermandy/GenD/blob/main/src/retinaface.py
#   https://github.com/yermandy/GenD/blob/main/detector.py
# ---------------------------------------------------------------------------


def distance2bbox(points, distance, max_shape=None):
    """Decode distance prediction to bounding box."""
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    if max_shape is not None:
        x1 = np.clip(x1, 0, max_shape[1])
        y1 = np.clip(y1, 0, max_shape[0])
        x2 = np.clip(x2, 0, max_shape[1])
        y2 = np.clip(y2, 0, max_shape[0])
    return np.stack([x1, y1, x2, y2], axis=-1)


def distance2kps(points, distance, max_shape=None):
    """Decode distance prediction to 5-point facial landmarks."""
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, i % 2] + distance[:, i]
        py = points[:, i % 2 + 1] + distance[:, i + 1]
        if max_shape is not None:
            px = np.clip(px, 0, max_shape[1])
            py = np.clip(py, 0, max_shape[0])
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)


class RetinaFace:
    """GenD's ONNX RetinaFace detector (buffalo_l/det_10g.onnx)."""

    def __init__(self, model_file=None, session=None, providers=("CPUExecutionProvider",)):
        self.model_file = model_file
        self.session = session
        self.taskname = "detection"
        if self.session is None:
            assert self.model_file is not None
            assert os.path.exists(self.model_file)
            sess_options = onnxruntime.SessionOptions()
            sess_options.intra_op_num_threads = int(os.environ.get("OMP_NUM_THREADS", 1))
            sess_options.inter_op_num_threads = int(os.environ.get("OMP_NUM_THREADS", 1))
            try:
                self.session = onnxruntime.InferenceSession(
                    self.model_file, sess_options, providers=list(providers)
                )
            except Exception:
                self.session = onnxruntime.InferenceSession(
                    self.model_file, sess_options, providers=["CPUExecutionProvider"]
                )
        self.center_cache = {}
        self.nms_thresh = 0.4
        self.det_thresh = 0.5
        self._init_vars()

    def _init_vars(self):
        input_cfg = self.session.get_inputs()[0]
        input_shape = input_cfg.shape
        if isinstance(input_shape[2], str):
            self.input_size = None
        else:
            self.input_size = tuple(input_shape[2:4][::-1])
        input_name = input_cfg.name
        self.input_shape = input_shape
        outputs = self.session.get_outputs()
        output_names = [o.name for o in outputs]
        self.input_name = input_name
        self.output_names = output_names
        self.input_mean = 127.5
        self.input_std = 128.0
        self.use_kps = False
        self._anchor_ratio = 1.0
        self._num_anchors = 1
        if len(outputs) == 6:
            self.fmc = 3
            self._feat_stride_fpn = [8, 16, 32]
            self._num_anchors = 2
        elif len(outputs) == 9:
            self.fmc = 3
            self._feat_stride_fpn = [8, 16, 32]
            self._num_anchors = 2
            self.use_kps = True
        elif len(outputs) == 10:
            self.fmc = 5
            self._feat_stride_fpn = [8, 16, 32, 64, 128]
            self._num_anchors = 1
        elif len(outputs) == 15:
            self.fmc = 5
            self._feat_stride_fpn = [8, 16, 32, 64, 128]
            self._num_anchors = 1
            self.use_kps = True

    def prepare(self, ctx_id, **kwargs):
        if ctx_id < 0:
            self.session.set_providers(["CPUExecutionProvider"])
        nms_thresh = kwargs.get("nms_thresh", None)
        if nms_thresh is not None:
            self.nms_thresh = nms_thresh
        det_thresh = kwargs.get("det_thresh", None)
        if det_thresh is not None:
            self.det_thresh = det_thresh
        input_size = kwargs.get("input_size", None)
        if input_size is not None:
            if self.input_size is not None:
                print("warning: det_size is already set in detection model, ignore")
            else:
                self.input_size = input_size

    def forward(self, img, threshold):
        scores_list = []
        bboxes_list = []
        kpss_list = []
        input_size = tuple(img.shape[0:2][::-1])
        blob = cv2.dnn.blobFromImage(
            img,
            1.0 / self.input_std,
            input_size,
            (self.input_mean, self.input_mean, self.input_mean),
            swapRB=True,
        )
        net_outs = self.session.run(self.output_names, {self.input_name: blob})

        input_height = blob.shape[2]
        input_width = blob.shape[3]
        fmc = self.fmc
        for idx, stride in enumerate(self._feat_stride_fpn):
            scores = net_outs[idx]
            bbox_preds = net_outs[idx + fmc] * stride
            if self.use_kps:
                kps_preds = net_outs[idx + fmc * 2] * stride
            height = input_height // stride
            width = input_width // stride
            key = (height, width, stride)
            if key in self.center_cache:
                anchor_centers = self.center_cache[key]
            else:
                anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
                anchor_centers = (anchor_centers * stride).reshape((-1, 2))
                if self._num_anchors > 1:
                    anchor_centers = np.stack([anchor_centers] * self._num_anchors, axis=1).reshape((-1, 2))
                if len(self.center_cache) < 100:
                    self.center_cache[key] = anchor_centers

            pos_inds = np.where(scores >= threshold)[0]
            bboxes = distance2bbox(anchor_centers, bbox_preds)
            pos_scores = scores[pos_inds]
            pos_bboxes = bboxes[pos_inds]
            scores_list.append(pos_scores)
            bboxes_list.append(pos_bboxes)
            if self.use_kps:
                kpss = distance2kps(anchor_centers, kps_preds)
                kpss = kpss.reshape((kpss.shape[0], -1, 2))
                pos_kpss = kpss[pos_inds]
                kpss_list.append(pos_kpss)
        return scores_list, bboxes_list, kpss_list

    def detect(self, img, input_size=None, max_num=0, metric="default"):
        assert input_size is not None or self.input_size is not None
        input_size = self.input_size if input_size is None else input_size

        im_ratio = float(img.shape[0]) / img.shape[1]
        model_ratio = float(input_size[1]) / input_size[0]
        if im_ratio > model_ratio:
            new_height = input_size[1]
            new_width = int(new_height / im_ratio)
        else:
            new_width = input_size[0]
            new_height = int(new_width * im_ratio)
        det_scale = float(new_height) / img.shape[0]
        resized_img = cv2.resize(img, (new_width, new_height))
        det_img = np.zeros((input_size[1], input_size[0], 3), dtype=np.uint8)
        det_img[:new_height, :new_width, :] = resized_img

        scores_list, bboxes_list, kpss_list = self.forward(det_img, self.det_thresh)

        scores = np.vstack(scores_list)
        scores_ravel = scores.ravel()
        order = scores_ravel.argsort()[::-1]
        bboxes = np.vstack(bboxes_list) / det_scale
        if self.use_kps:
            kpss = np.vstack(kpss_list) / det_scale
        pre_det = np.hstack((bboxes, scores)).astype(np.float32, copy=False)
        pre_det = pre_det[order, :]
        keep = self.nms(pre_det)
        det = pre_det[keep, :]
        if self.use_kps:
            kpss = kpss[order, :, :]
            kpss = kpss[keep, :, :]
        else:
            kpss = None
        if max_num > 0 and det.shape[0] > max_num:
            area = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
            img_center = img.shape[0] // 2, img.shape[1] // 2
            offsets = np.vstack(
                [(det[:, 0] + det[:, 2]) / 2 - img_center[1], (det[:, 1] + det[:, 3]) / 2 - img_center[0]]
            )
            offset_dist_squared = np.sum(np.power(offsets, 2.0), 0)
            values = area if metric == "max" else area - offset_dist_squared * 2.0
            bindex = np.argsort(values)[::-1][:max_num]
            det = det[bindex, :]
            if kpss is not None:
                kpss = kpss[bindex, :]
        return det, kpss

    def nms(self, dets):
        thresh = self.nms_thresh
        x1 = dets[:, 0]
        y1 = dets[:, 1]
        x2 = dets[:, 2]
        y2 = dets[:, 3]
        scores = dets[:, 4]

        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(ovr <= thresh)[0]
            order = order[inds + 1]

        return keep


def _cuda_available() -> bool:
    try:
        subprocess.check_output(["nvidia-smi"], stderr=subprocess.STDOUT)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def _ensure_retinaface_weights() -> Path:
    cache_path = Path.home() / ".cache" / "gend_test" / "det_10g.onnx"
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".onnx.tmp")
    print(f"Downloading RetinaFace weights to {cache_path} ...")
    urllib.request.urlretrieve(RETINAFACE_ONNX_URL, str(tmp_path))
    tmp_path.replace(cache_path)
    return cache_path


def prepare_retinaface_model(det_thres: float = 0.1, nms_thresh: float = 0.4) -> RetinaFace:
    model_file = _ensure_retinaface_weights()
    available = onnxruntime.get_available_providers()
    if "CUDAExecutionProvider" in available and _cuda_available():
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    detector = RetinaFace(str(model_file), providers=providers)
    detector.prepare(
        ctx_id=0,
        nms_thresh=nms_thresh,
        input_size=(640, 640),
        det_thresh=det_thres,
    )
    return detector


def align_face(
    img: np.ndarray,
    landmarks: np.ndarray,
    target_size: Optional[Tuple[int, int]] = None,
    scale: float = 1.3,
) -> Optional[np.ndarray]:
    """Align and crop a face using 5-point landmarks matching yermandy/GenD detector.py."""
    dst = np.array(
        [
            [0.34, 0.46],
            [0.66, 0.46],
            [0.5, 0.64],
            [0.37, 0.82],
            [0.63, 0.82],
        ],
        dtype=np.float32,
    )

    if target_size is None:
        desired_dists = np.linalg.norm(landmarks[:, None, :] - landmarks[None, :, :], axis=-1)
        dst_dists = np.linalg.norm(dst[:, None, :] - dst[None, :, :], axis=-1)
        upper_triangle_indices = np.triu_indices(len(dst), k=1)
        dst_dists = dst_dists[upper_triangle_indices]
        desired_dists = desired_dists[upper_triangle_indices]
        approx_size = int(np.round(np.mean(desired_dists / dst_dists) * scale))
        if approx_size <= 0:
            return None
        target_size = (approx_size, approx_size)

    dst[:, 0] = dst[:, 0] * target_size[0]
    dst[:, 1] = dst[:, 1] * target_size[1]

    margin_rate = scale - 1.0
    x_margin = target_size[0] * margin_rate / 2.0
    y_margin = target_size[1] * margin_rate / 2.0

    dst[:, 0] += x_margin
    dst[:, 1] += y_margin

    dst[:, 0] *= target_size[0] / (target_size[0] + 2 * x_margin)
    dst[:, 1] *= target_size[1] / (target_size[1] + 2 * y_margin)

    src = landmarks.astype(np.float32)
    M = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)[0]
    if M is None or target_size[0] <= 0 or target_size[1] <= 0:
        return None

    return cv2.warpAffine(img, M, target_size, flags=cv2.INTER_LINEAR)


# ---------------------------------------------------------------------------
# Three-group sampling, OpenCV uniform frame decoding, and face-cropped scoring
# ---------------------------------------------------------------------------


def sample_three_groups(manifest_path: Path, n_per_group: int, seed: int) -> pd.DataFrame:
    """Sample real, sdfvd fake, and synthforensics fake videos separately."""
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
            print(
                f"[INFO] Group '{group_name}': requested {n_per_group}, "
                f"using all {take} available."
            )
        else:
            print(f"[INFO] Group '{group_name}': sampled {take} of {len(subset)} available.")
        chosen = subset.sample(n=take, random_state=seed).copy()
        chosen["_group"] = group_name
        sampled_parts.append(chosen)

    if not sampled_parts:
        raise ValueError(f"No videos matched any group in {manifest_path}")

    return pd.concat(sampled_parts, ignore_index=True)


def extract_uniform_bgr_frames(video_path: Path, num_frames: int = 16) -> List[Tuple[int, np.ndarray]]:
    """Extract `num_frames` uniformly spaced BGR frames using OpenCV."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    frames: List[Tuple[int, np.ndarray]] = []
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames > 0:
            indices = np.linspace(0, total_frames - 1, num=num_frames, dtype=int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame_bgr = cap.read()
                if ok and frame_bgr is not None:
                    frames.append((int(idx), frame_bgr))

        if len(frames) == 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            all_bgr: List[np.ndarray] = []
            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                all_bgr.append(frame_bgr)
            if not all_bgr:
                raise RuntimeError(f"Decoded 0 frames from video: {video_path}")
            pick = np.linspace(0, len(all_bgr) - 1, num=num_frames, dtype=int)
            frames = [(int(i), all_bgr[int(i)]) for i in pick]
    finally:
        cap.release()

    return frames


@torch.no_grad()
def score_video_facecrop(
    model: GenD,
    detector: RetinaFace,
    video_path: Path,
    raw_path: str,
    device: torch.device,
    num_frames: int = 16,
    scale: float = 1.3,
) -> Tuple[Optional[float], str, int, int]:
    """Detect and align the largest face per frame, then average P(fake)."""
    bgr_frames = extract_uniform_bgr_frames(video_path, num_frames=num_frames)
    aligned_pil_frames: List[Image.Image] = []
    frames_skipped = 0

    for frame_idx, frame_bgr in bgr_frames:
        try:
            xyxy, landmarks = detector.detect(frame_bgr)
        except Exception as exc:
            print(f"  [skip] {raw_path} frame {frame_idx}: detection error ({exc})")
            frames_skipped += 1
            continue

        if len(xyxy) == 0 or landmarks is None or len(landmarks) == 0:
            print(f"  [skip] {raw_path} frame {frame_idx}: no face detected")
            frames_skipped += 1
            continue

        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        best_idx = int(np.argmax(areas))
        aligned_bgr = align_face(frame_bgr, landmarks[best_idx], target_size=None, scale=scale)
        if aligned_bgr is None or aligned_bgr.size == 0:
            print(f"  [skip] {raw_path} frame {frame_idx}: face alignment failed")
            frames_skipped += 1
            continue

        aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
        aligned_pil_frames.append(Image.fromarray(aligned_rgb))

    frames_used = len(aligned_pil_frames)
    if frames_used == 0:
        print(f"  [no_face_detected] {raw_path}: 0/{len(bgr_frames)} usable face frames")
        return None, "no_face_detected", 0, frames_skipped

    tensors = torch.stack([model.feature_extractor.preprocess(img) for img in aligned_pil_frames]).to(device)
    logits = model(tensors)
    probs = logits.softmax(dim=-1)
    p_fake = probs[:, 1]
    gend_score = float(p_fake.mean().item())
    gend_verdict = "fake" if gend_score >= 0.5 else "real"
    return round(gend_score, 6), gend_verdict, frames_used, frames_skipped


def print_group_summaries(out_df: pd.DataFrame) -> None:
    """Print one breakdown table and summary per sampled group."""
    display_cols = [
        "path",
        "source",
        "generator",
        "true_label",
        "gend_score",
        "gend_verdict",
        "frames_used",
        "frames_skipped_no_face",
    ]
    for group_name, _, _ in GROUPS:
        sub = out_df[out_df["_group"] == group_name]
        print(f"\n=== Group: {group_name} (n={len(sub)}) ===")
        if sub.empty:
            print("(no rows)")
            continue
        print(sub[display_cols].to_string(index=False))

        scored = sub[sub["gend_verdict"] != "no_face_detected"]
        n_no_face = int((sub["gend_verdict"] == "no_face_detected").sum())
        if scored.empty:
            print(f"Summary [{group_name}]: 0/{len(sub)} scored ({n_no_face} no_face_detected)")
            continue

        mean_score = float(scored["gend_score"].mean())
        correct = int((scored["true_label"] == scored["gend_verdict"]).sum())
        n_scored = len(scored)
        acc = correct / n_scored * 100.0
        metric_name = "specificity (real match)" if group_name == "real" else "accuracy"
        print(
            f"Summary [{group_name}]: {metric_name}={correct}/{n_scored} ({acc:.1f}%), "
            f"mean_score={mean_score:.4f}, no_face_detected={n_no_face}/{len(sub)}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Face-cropped spot-check for yermandy/GenD_CLIP_L_14 across real, sdfvd, and synthforensics."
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
        default=Path("experiments/gend_test/gend_facecrop_results.csv"),
        help="Output CSV path.",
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
        help="Random seed for reproducible sampling per group (default: 42).",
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
    manifest_path = args.manifest
    if not manifest_path.exists():
        backend_relative = Path(__file__).resolve().parents[2] / manifest_path
        if backend_relative.exists():
            manifest_path = backend_relative
        else:
            raise FileNotFoundError(f"Manifest not found: {args.manifest}")

    sampled_df = sample_three_groups(manifest_path, n_per_group=args.n_per_group, seed=args.seed)

    print(f"Preparing RetinaFace detector (det_thres={args.det_thres}, scale={args.scale}) ...")
    detector = prepare_retinaface_model(det_thres=args.det_thres, nms_thresh=0.4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {MODEL_ID} on device={device} ...")
    model = GenD.from_pretrained(MODEL_ID)
    model.eval()
    model.to(device)

    rows = []
    for _, row in sampled_df.iterrows():
        raw_path = str(row["path"])
        source = str(row["source"])
        generator = str(row["generator"])
        true_label = str(row["label"])
        group_name = str(row["_group"])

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
                "_group": group_name,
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

    out_df = pd.DataFrame(rows)
    csv_cols = [
        "path",
        "source",
        "generator",
        "true_label",
        "gend_score",
        "gend_verdict",
        "frames_used",
        "frames_skipped_no_face",
    ]
    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df[csv_cols].to_csv(out_path, index=False)

    print_group_summaries(out_df)
    print(f"\nSaved results to: {out_path}")


if __name__ == "__main__":
    main()
