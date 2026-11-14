"""
backend/core/preprocessor.py
============================
Sits between video_loader.py and all 5 detection agents.
Converts raw VideoData -> agent-specific inputs without destroying signals.

Stream routing:
  Agent 1 (Visual)        -> aligned face patches (224x224 BGR) on sampled frames
                             + face_detected_mask (real face vs full-frame fallback)
  Agent 2 (Temporal)      -> continuous face bboxes + expanded ROIs at effective_fps
  Agent 3 (Frequency)     -> native unresized raw_frames (ZERO resizing/filtering)
  Agent 4 (Audio-Visual)  -> continuous lip crops at effective_fps + 16kHz mono audio
  Agent 5 (Universal)     -> full scene frames resized to 224x224 on sampled frames
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml
from loguru import logger

# Ensure backend/ is importable when running this file directly via CLI
_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

try:
    from insightface.app import FaceAnalysis
    from insightface.utils import face_align
    _INSIGHTFACE_AVAILABLE = True
except ImportError:
    _INSIGHTFACE_AVAILABLE = False
    logger.warning(
        "InsightFace not installed — face alignment disabled. "
        "Install: pip install insightface onnxruntime"
    )

from core.video_loader import VideoData, VideoLoader

_DEFAULT_CONFIG_PATH = _BACKEND_DIR / "configs" / "config.yaml"


def _load_config(path: Path = _DEFAULT_CONFIG_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"config.yaml not found at {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

@dataclass
class FaceDetection:
    """Single face detection result for one video frame."""

    frame_idx: int                             # Index into temporal_frames
    bbox: np.ndarray                           # shape (4,) int32 — [x1, y1, x2, y2]
    landmarks5: np.ndarray                     # shape (5, 2) float32 — eyes, nose, mouth corners
    det_score: float                           # Detection confidence [0.0 - 1.0]
    lip_crop: np.ndarray                       # shape (H, W, 3) BGR — lip region for Agent 4
    face_roi: np.ndarray                       # shape (H, W, 3) BGR — expanded face context for Agent 2
    aligned_crop: Optional[np.ndarray] = None  # shape (224, 224, 3) BGR — for Agent 1 (sampled)


@dataclass
class PreprocessedData:
    """
    Container for all agent-specific preprocessed data.
    One PreprocessedData object per video/image analyzed.
    """

    # --- Source metadata ---
    file_path: str = ""
    file_name: str = ""
    is_video: bool = True
    total_sampled_frames: int = 0
    total_temporal_frames: int = 0
    fps: float = 0.0                    # Original source FPS
    effective_fps: float = 0.0          # Normalized FPS of temporal_frames (~30fps)
    has_audio: bool = False
    duration_s: float = 0.0

    # --- Timestamps (for timeline charts & A/V sync alignment) ---
    timestamps: list[float] = field(default_factory=list)
    temporal_timestamps: list[float] = field(default_factory=list)

    # --- Agent 1 — Visual Artifacts (Sampled cadence) ---
    face_crops_224: list[np.ndarray] = field(default_factory=list)
    face_detected_mask: list[bool] = field(default_factory=list)
    # True = genuine aligned face crop; False = full-frame fallback

    # --- Agent 2 — Temporal Consistency (Continuous effective_fps cadence) ---
    face_bboxes: list[Optional[np.ndarray]] = field(default_factory=list)
    face_rois: list[Optional[np.ndarray]] = field(default_factory=list)

    # --- Agent 3 — Frequency Domain (Sampled cadence, NATIVE resolution) ---
    raw_frames: list[np.ndarray] = field(default_factory=list)
    # Unresized native frames from VideoData.raw_frames (preserves 8x8 DCT & FFT spikes)

    # --- Agent 4 — Audio-Visual Sync (Continuous effective_fps cadence + audio) ---
    lip_crops: list[Optional[np.ndarray]] = field(default_factory=list)
    audio_array: Optional[np.ndarray] = None   # shape (N,) mono float32
    audio_sr: int = 16000

    # --- Agent 5 — Universal AI Detector (Sampled cadence) ---
    full_frames_224: list[np.ndarray] = field(default_factory=list)

    # --- Detection statistics ---
    face_detected_count: int = 0        # Faces found across temporal frames
    sampled_face_count: int = 0         # Faces found across sampled frames
    face_missing_frames: list[int] = field(default_factory=list)
    detection_rate: float = 0.0         # face_detected_count / total_temporal_frames

    # --- Status & timing ---
    preprocess_time_s: float = 0.0
    error: Optional[str] = None

class Preprocessor:
    """
    Converts VideoData -> PreprocessedData for all 5 agents.
    """

    def __init__(self, config_path: Path = _DEFAULT_CONFIG_PATH):
        cfg = _load_config(config_path)
        sys_cfg    = cfg.get("system", {})
        video_cfg  = cfg.get("video", {})
        visual_cfg = cfg.get("agents", {}).get("visual", {})
        prep_cfg   = cfg.get("preprocessor", {})

        self.device: str = sys_cfg.get("device", "directml").lower()
        self.face_crop_size: int = prep_cfg.get("face_crop_size", 224)

        # Default ROI expansion uses agents.visual.face_margin (e.g. 0.2 -> 1.2x)
        default_expand = 1.0 + float(visual_cfg.get("face_margin", 0.25))
        self.roi_expand: float = float(prep_cfg.get("roi_expand", default_expand))

        # Lip region expansion relative to mouth corner width
        self.lip_expand: float = float(prep_cfg.get("lip_expand", 1.6))

        # Face detection confidence threshold (aligned with video.face_confidence)
        self.min_det_score: float = float(
            prep_cfg.get("min_det_score", video_cfg.get("face_confidence", 0.75))
        )

        # InsightFace model: "buffalo_sc" (fast, lightweight) or "buffalo_l" (heavier)
        self.insightface_model: str = prep_cfg.get("insightface_model", "buffalo_sc")

        self._face_app: Optional[FaceAnalysis] = None

        logger.info(
            f"Preprocessor initialized | device={self.device} | "
            f"crop={self.face_crop_size}px | roi_expand={self.roi_expand:.2f} | "
            f"lip_expand={self.lip_expand:.2f} | min_score={self.min_det_score:.2f} | "
            f"model={self.insightface_model}"
        )

    def _get_providers(self) -> tuple[list[str], int]:
        """Select ONNX Runtime execution providers matching system.device."""
        if self.device == "directml":
            return ["DmlExecutionProvider", "CPUExecutionProvider"], 0
        if self.device == "cuda":
            return ["CUDAExecutionProvider", "CPUExecutionProvider"], 0
        return ["CPUExecutionProvider"], -1

    def _get_face_app(self) -> Optional[FaceAnalysis]:
        """Lazy-load InsightFace on first run."""
        if self._face_app is not None:
            return self._face_app

        if not _INSIGHTFACE_AVAILABLE:
            logger.warning(
                "InsightFace unavailable — falling back to full-frame crops"
            )
            return None

        providers, ctx_id = self._get_providers()
        logger.info(
            f"Loading InsightFace '{self.insightface_model}' with providers={providers}"
        )

        try:
            app = FaceAnalysis(
                name=self.insightface_model,
                allowed_modules=["detection"],
                providers=providers,
            )
            app.prepare(ctx_id=ctx_id, det_size=(640, 640))
            self._face_app = app
            logger.info(f"InsightFace loaded successfully ({self.insightface_model})")
        except Exception as e:
            logger.warning(
                f"InsightFace hardware init failed ({e}) — retrying on CPUExecutionProvider"
            )
            try:
                app = FaceAnalysis(
                    name=self.insightface_model,
                    allowed_modules=["detection"],
                    providers=["CPUExecutionProvider"],
                )
                app.prepare(ctx_id=-1, det_size=(640, 640))
                self._face_app = app
                logger.info("InsightFace loaded on CPU fallback")
            except Exception as cpu_err:
                logger.error(f"InsightFace failed completely: {cpu_err}")
                return None

        return self._face_app


    def run(self, video_data: VideoData) -> PreprocessedData:
        """
        Convert VideoData -> PreprocessedData.

        Processes continuous temporal_frames for Agents 2 & 4, and aligns
        sampled frames (frames + native raw_frames) for Agents 1, 3 & 5.
        """
        t_start = time.perf_counter()

        # Propagate upstream VideoLoader errors cleanly
        if video_data.error:
            logger.error(f"Cannot preprocess failed VideoData: {video_data.error}")
            return PreprocessedData(
                file_path=video_data.file_path,
                file_name=video_data.file_name,
                error=video_data.error,
            )

        temporal_frames = video_data.temporal_frames or video_data.frames
        temporal_ts     = video_data.temporal_timestamps or video_data.timestamps
        sampled_frames  = video_data.frames
        native_raw      = video_data.raw_frames or video_data.frames
        sampled_ts      = video_data.timestamps
        sample_rate     = (
            max(1, int(video_data.sample_rate_used or 1))
            if video_data.temporal_frames
            else 1
        )

        total_temporal = len(temporal_frames)
        total_sampled  = len(sampled_frames)

        if total_temporal == 0:
            err_msg = "No frames available in VideoData for preprocessing"
            logger.error(err_msg)
            return PreprocessedData(
                file_path=video_data.file_path,
                file_name=video_data.file_name,
                error=err_msg,
            )

        effective_fps = (
            video_data.effective_fps
            if video_data.effective_fps > 0
            else video_data.fps
        )

        logger.info(
            f"Preprocessing {video_data.file_name} | "
            f"temporal={total_temporal} frames @ {effective_fps:.1f}fps | "
            f"sampled={total_sampled} frames | "
            f"has_audio={video_data.has_audio}"
        )

        # Agent 3 receives native unresized frames directly (zero signal loss)
        result = PreprocessedData(
            file_path=video_data.file_path,
            file_name=video_data.file_name,
            is_video=video_data.is_video,
            total_sampled_frames=total_sampled,
            total_temporal_frames=total_temporal,
            fps=video_data.fps,
            effective_fps=effective_fps,
            has_audio=video_data.has_audio and video_data.audio_array is not None,
            duration_s=video_data.analyzed_duration,
            timestamps=list(sampled_ts),
            temporal_timestamps=list(temporal_ts),
            raw_frames=list(native_raw),
            audio_array=video_data.audio_array,
            audio_sr=video_data.audio_sr,
        )

        face_app = self._get_face_app()

        # Pass 1: Continuous temporal stream (for Agents 2 & 4)
        # Caches detections on sampled indices (t_idx % sample_rate == 0)
        sampled_detections: dict[int, Optional[FaceDetection]] = {}

        for t_idx, frame in enumerate(temporal_frames):
            is_sampled_step = (t_idx % sample_rate == 0)
            det = self._detect_face(
                face_app=face_app,
                frame=frame,
                frame_idx=t_idx,
                compute_aligned=is_sampled_step,
            )

            if is_sampled_step:
                s_idx = t_idx // sample_rate
                sampled_detections[s_idx] = det

            if det is None:
                result.face_bboxes.append(None)
                result.face_rois.append(None)
                result.lip_crops.append(None)
                result.face_missing_frames.append(t_idx)
            else:
                result.face_detected_count += 1
                result.face_bboxes.append(det.bbox)
                result.face_rois.append(det.face_roi)
                result.lip_crops.append(det.lip_crop)

        # Pass 2: Sampled stream (for Agents 1 & 5)
        for s_idx, s_frame in enumerate(sampled_frames):
            full_224 = cv2.resize(
                s_frame,
                (self.face_crop_size, self.face_crop_size),
                interpolation=cv2.INTER_AREA,
            )
            result.full_frames_224.append(full_224)

            det = sampled_detections.get(s_idx)
            if det is not None and det.aligned_crop is not None:
                result.face_crops_224.append(det.aligned_crop)
                result.face_detected_mask.append(True)
                result.sampled_face_count += 1
            else:
                result.face_crops_224.append(full_224)
                result.face_detected_mask.append(False)

        # Final statistics
        result.detection_rate = (
            round(result.face_detected_count / total_temporal, 4)
            if total_temporal > 0
            else 0.0
        )
        result.preprocess_time_s = round(time.perf_counter() - t_start, 3)

        fps_speed = (
            total_temporal / result.preprocess_time_s
            if result.preprocess_time_s > 0
            else 0.0
        )
        logger.info(
            f"Preprocess complete | temporal_faces={result.face_detected_count}/{total_temporal} "
            f"({result.detection_rate:.1%}) | sampled_faces={result.sampled_face_count}/{total_sampled} | "
            f"time={result.preprocess_time_s:.2f}s ({fps_speed:.1f} fps)"
        )

        if result.detection_rate < 0.5:
            logger.warning(
                f"Low face detection rate ({result.detection_rate:.1%}) — "
                f"content_router will boost Agent 5 (Universal) weight if needed."
            )

        return result


    def _detect_face(
        self,
        face_app: Optional[FaceAnalysis],
        frame: np.ndarray,
        frame_idx: int,
        compute_aligned: bool = True,
    ) -> Optional[FaceDetection]:
        """Run InsightFace on one frame and extract crops for active agents."""
        if face_app is None:
            return None

        try:
            faces = face_app.get(frame)
        except Exception as e:
            logger.debug(f"InsightFace error on frame {frame_idx}: {e}")
            return None

        if not faces:
            return None

        best = max(faces, key=lambda f: float(f.det_score))

        if float(best.det_score) < self.min_det_score:
            return None

        bbox = best.bbox.astype(np.int32)
        kps  = best.kps

        aligned = (
            self._get_aligned_crop(frame, kps)
            if compute_aligned
            else None
        )
        roi = self._get_roi_crop(frame, bbox, expand=self.roi_expand)
        lip = self._get_lip_crop(frame, kps)

        return FaceDetection(
            frame_idx=frame_idx,
            bbox=bbox,
            landmarks5=kps,
            det_score=float(best.det_score),
            lip_crop=lip,
            face_roi=roi,
            aligned_crop=aligned,
        )

    # ----------------------------------------------------------
    # Crop helpers
    # ----------------------------------------------------------

    def _get_aligned_crop(
        self,
        frame: np.ndarray,
        kps: np.ndarray,
    ) -> np.ndarray:
        """Align face using 5-point landmarks -> (face_crop_size, face_crop_size, 3) BGR."""
        if not _INSIGHTFACE_AVAILABLE:
            return cv2.resize(frame, (self.face_crop_size, self.face_crop_size))

        try:
            return face_align.norm_crop(
                frame,
                landmark=kps,
                image_size=self.face_crop_size,
            )
        except Exception as e:
            logger.debug(f"face_align.norm_crop failed, using resize fallback: {e}")
            return cv2.resize(frame, (self.face_crop_size, self.face_crop_size))

    def _get_roi_crop(
        self,
        frame: np.ndarray,
        bbox: np.ndarray,
        expand: float = 1.25,
    ) -> np.ndarray:
        """Expand bbox centered on face and clamp to frame bounds."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])

        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        half_w = (x2 - x1) * expand / 2.0
        half_h = (y2 - y1) * expand / 2.0

        nx1 = max(0, int(cx - half_w))
        ny1 = max(0, int(cy - half_h))
        nx2 = min(w, int(cx + half_w))
        ny2 = min(h, int(cy + half_h))

        crop = frame[ny1:ny2, nx1:nx2]
        if crop.size == 0:
            return cv2.resize(frame, (self.face_crop_size, self.face_crop_size))

        return crop

    def _get_lip_crop(
        self,
        frame: np.ndarray,
        kps: np.ndarray,
    ) -> np.ndarray:
        """
        Extract lip region from mouth corner landmarks (kps[3], kps[4])
        with vertical headroom so wide-open mouths are not clipped.
        """
        h, w = frame.shape[:2]

        m_left  = kps[3]
        m_right = kps[4]

        mouth_width = float(np.linalg.norm(m_right - m_left))
        if mouth_width < 4.0:
            return np.zeros((32, 64, 3), dtype=np.uint8)

        cx = (m_left[0] + m_right[0]) / 2.0
        # Slight downward offset accounts for jaw drop when mouth opens
        cy = (m_left[1] + m_right[1]) / 2.0 + (mouth_width * 0.06)

        half_w = mouth_width * self.lip_expand / 2.0
        half_h = half_w * 0.85

        x1 = max(0, int(cx - half_w))
        y1 = max(0, int(cy - half_h))
        x2 = min(w, int(cx + half_w))
        y2 = min(h, int(cy + half_h))

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros((32, 64, 3), dtype=np.uint8)

        return crop


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stdout, level="DEBUG")

    if len(sys.argv) < 2:
        print("Usage: python preprocessor.py <path_to_video>")
        print("Example: python preprocessor.py test.mp4")
        sys.exit(0)

    video_path = sys.argv[1]

    loader     = VideoLoader()
    video_data = loader.load(video_path)

    preprocessor = Preprocessor()
    result       = preprocessor.run(video_data)

    if result.error:
        print(f"\n❌ ERROR: {result.error}")
        sys.exit(1)

    print("\n── PreprocessedData Summary ──────────────────────────────────")
    print(f"  File name         : {result.file_name}")
    print(f"  Temporal frames   : {result.total_temporal_frames} @ {result.effective_fps:.1f}fps")
    print(f"  Sampled frames    : {result.total_sampled_frames}")
    print(f"  Duration          : {result.duration_s:.2f}s")
    print(f"  Has audio         : {result.has_audio}")
    print(f"  Preprocess time   : {result.preprocess_time_s:.2f}s")
    print()
    print("── Detection Stats ───────────────────────────────────────────")
    print(f"  Temporal faces    : {result.face_detected_count}/{result.total_temporal_frames} ({result.detection_rate:.1%})")
    print(f"  Sampled faces     : {result.sampled_face_count}/{result.total_sampled_frames}")
    missing_preview = result.face_missing_frames[:10]
    suffix = "..." if len(result.face_missing_frames) > 10 else ""
    print(f"  Missing frames    : {missing_preview}{suffix}")
    print()
    print("── Agent Inputs ──────────────────────────────────────────────")
    print(f"  Agent 1 crops     : {len(result.face_crops_224)} x 224x224 BGR (aligned face)")
    print(f"  Agent 2 bboxes    : {sum(b is not None for b in result.face_bboxes)} non-None bboxes")
    print(f"  Agent 2 ROIs      : {sum(r is not None for r in result.face_rois)} non-None ROI crops")
    print(f"  Agent 3 raw       : {len(result.raw_frames)} native-res frames (untouched)")
    print(f"  Agent 4 lips      : {sum(l is not None for l in result.lip_crops)} non-None lip crops")
    if result.audio_array is not None:
        print(f"  Agent 4 audio     : shape={result.audio_array.shape} sr={result.audio_sr}Hz")
    else:
        print(f"  Agent 4 audio     : NO AUDIO")
    print(f"  Agent 5 full224   : {len(result.full_frames_224)} x 224x224 BGR (full frame)")
    print()
