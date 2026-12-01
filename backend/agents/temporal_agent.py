from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from loguru import logger

# Ensure backend/ is importable when running directly
_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from agents.base_agent import AgentResult, BaseAgent
from core.preprocessor import PreprocessedData



_NORM_ROI_SIZE: int       = 224    # Standardized ROI size (prevents LK size mismatch)
_REF_FPS: float           = 30.0   # Reference FPS for time-delta step normalization
_MAX_DT_FACE_S: float     = 0.15   # Max elapsed time gap (s) for face-ROI transitions
_MAX_DT_FULL_S: float     = 1.50   # Max elapsed time gap (s) for sampled full-frame mode

_OF_WIN_SIZE: int         = 15     # Lucas-Kanade window size (pixels)
_OF_MAX_LEVEL: int        = 3      # Optical-flow pyramid levels
_OF_MAX_CORNERS: int      = 100    # Shi-Tomasi corners per frame

_LM_MIN_FRAMES: int       = 3      # Min valid frames for landmark analysis
_LM_MAX_FRAME_GAP: int    = 3      # Max index gap for landmark jitter pairs
_LM_JITTER_THRESH: float  = 3.0    # Pixels in 224x224 space — jitter above this -> flag

_TD_DIFF_THRESH: float    = 0.08   # Normalized mean diff per 30fps step above this -> flag

_SCORE_FLAG_THRESH: float = 0.60   # Per-signal threshold to raise an anomaly flag


@dataclass
class TemporalMetadata:
    """Rich debug information returned inside AgentResult.metadata."""

    n_frames:               int             = 0
    valid_frames:           int             = 0
    full_frame_fallback:    bool            = False
    optical_flow_score:     Optional[float] = None
    landmark_score:         Optional[float] = None
    temporal_diff_score:    Optional[float] = None
    mean_flow_magnitude:    Optional[float] = None
    flow_variance:          Optional[float] = None
    mean_landmark_jitter:   Optional[float] = None
    mean_frame_diff:        Optional[float] = None
    optical_flow_available: bool            = False
    landmark_available:     bool            = False


# ====================================================================
# TemporalAgent
# ====================================================================

class TemporalAgent(BaseAgent):
    """
    Agent 2 — Temporal Consistency.

    Inputs used from PreprocessedData:
        data.face_rois           : List[Optional[np.ndarray]] BGR expanded face crops
        data.face_crops_224      : List[np.ndarray] fallback if face_rois empty
        data.temporal_timestamps : List[float] continuous timestamps in seconds

    Inherits from BaseAgent — implements name, weight, and analyze().
    Runs entirely on CPU via OpenCV + MediaPipe.
    """

    @property
    def name(self) -> str:
        return "temporal"

    @property
    def weight(self) -> float:
        return float(self._cfg.get("weight", 0.25))

    def __init__(
        self,
        config_path: Optional[Path] = None,
        fallback_flow_only: bool = True,
    ) -> None:
        if config_path:
            super().__init__(config_path)
        else:
            super().__init__()

        # Sub-signal weights
        self._w_flow: float = float(self._get_cfg("weight_flow", 0.40))
        self._w_lm:   float = float(self._get_cfg("weight_landmark", 0.40))
        self._w_td:   float = float(self._get_cfg("weight_temporal_diff", 0.20))
        self._fallback_flow_only: bool = fallback_flow_only

        # MediaPipe FaceMesh (lazy-loaded on first run)
        self._mp_face_mesh: Optional[Any] = None
        self._mp_loaded: bool = False

        logger.info(
            f"[{self.name}] TemporalAgent initialized | "
            f"w_flow={self._w_flow} w_lm={self._w_lm} w_td={self._w_td}"
        )

    # ----------------------------------------------------------------
    # MediaPipe lazy loader
    # ----------------------------------------------------------------

    def _load_mediapipe(self) -> bool:
        """
        Lazy-load MediaPipe FaceMesh.
        Uses static_image_mode=True so MediaPipe's internal temporal smoothing
        does not mask frame-to-frame GAN landmark jitter.
        """
        if self._mp_loaded:
            return self._mp_face_mesh is not None

        try:
            import mediapipe as mp  # type: ignore
            self._mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
            )
            logger.debug(f"[{self.name}] MediaPipe FaceMesh loaded.")
        except Exception as exc:
            logger.warning(
                f"[{self.name}] MediaPipe unavailable — {exc}. "
                "Landmark analysis disabled."
            )
            self._mp_face_mesh = None

        self._mp_loaded = True
        return self._mp_face_mesh is not None

    # ----------------------------------------------------------------
    # ROI Normalization Helper
    # ----------------------------------------------------------------

    @staticmethod
    def _normalize_rois(
        raw_rois: List[Optional[np.ndarray]],
    ) -> List[Optional[np.ndarray]]:
        """
        Ensure every valid ROI has uniform (_NORM_ROI_SIZE, _NORM_ROI_SIZE, 3)
        dimensions so Lucas-Kanade pyramids never fail on variable bbox sizes
        and landmark jitter is measured on a consistent coordinate scale.
        """
        normalized: List[Optional[np.ndarray]] = []
        target_shape = (_NORM_ROI_SIZE, _NORM_ROI_SIZE)

        for roi in raw_rois:
            if roi is None or roi.size == 0:
                normalized.append(None)
                continue

            if roi.shape[:2] != target_shape:
                resized = cv2.resize(roi, target_shape, interpolation=cv2.INTER_AREA)
                normalized.append(resized)
            else:
                normalized.append(roi)

        return normalized

    # ----------------------------------------------------------------
    # Signal 1: Optical Flow (Lucas-Kanade)
    # ----------------------------------------------------------------

    def _optical_flow_score(
        self,
        rois: List[Optional[np.ndarray]],
        timestamps: List[float],
        max_dt: float = _MAX_DT_FACE_S,
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Lucas-Kanade sparse optical flow on normalized frames.
        Normalizes displacements by actual elapsed timestamp delta (scaled to
        30fps step units) so varying sample rates across sources do not distort
        flow magnitudes.
        """
        valid_idx = [i for i, crop in enumerate(rois) if crop is not None]
        if len(valid_idx) < 2:
            return 0.5, {
                "optical_flow_available": False,
                "mean_flow_magnitude": None,
                "flow_variance": None,
            }

        grays = {
            i: cv2.cvtColor(rois[i], cv2.COLOR_BGR2GRAY)  # type: ignore[arg-type]
            for i in valid_idx
        }

        lk_params = dict(
            winSize=(_OF_WIN_SIZE, _OF_WIN_SIZE),
            maxLevel=_OF_MAX_LEVEL,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                10,
                0.03,
            ),
        )
        feature_params = dict(
            maxCorners=_OF_MAX_CORNERS,
            qualityLevel=0.3,
            minDistance=7,
            blockSize=7,
        )

        all_magnitudes: List[float] = []

        for k in range(len(valid_idx) - 1):
            i0, i1 = valid_idx[k], valid_idx[k + 1]
            dt = float(timestamps[i1] - timestamps[i0])
            if dt <= 1e-4 or dt > max_dt:
                continue
            eff_gap = max(dt * _REF_FPS, 1e-3)

            prev, curr = grays[i0], grays[i1]

            p0 = cv2.goodFeaturesToTrack(prev, mask=None, **feature_params)
            if p0 is None or len(p0) < 5:
                continue

            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, curr, p0, None, **lk_params)
            if p1 is None or st is None:
                continue

            good_prev = p0[st == 1]
            good_curr = p1[st == 1]
            if len(good_prev) < 3:
                continue

            diffs = (good_curr - good_prev) / eff_gap
            magnitudes = np.sqrt(diffs[:, 0] ** 2 + diffs[:, 1] ** 2)
            all_magnitudes.extend(magnitudes.tolist())

        if not all_magnitudes:
            return 0.5, {
                "optical_flow_available": False,
                "mean_flow_magnitude": None,
                "flow_variance": None,
            }

        arr = np.asarray(all_magnitudes, dtype=np.float32)
        mean_mag = float(np.mean(arr))
        variance = float(np.var(arr))
        cv = float(np.std(arr) / (mean_mag + 1e-6))

        score = float(1.0 / (1.0 + np.exp(-2.0 * (cv - 1.0))))
        score = float(np.clip(score, 0.0, 1.0))

        return score, {
            "optical_flow_available": True,
            "mean_flow_magnitude": round(mean_mag, 4),
            "flow_variance": round(variance, 4),
        }

    # ----------------------------------------------------------------
    # Signal 2: Landmark Jitter (MediaPipe 468 Keypoints)
    # ----------------------------------------------------------------

    def _landmark_jitter_score(
        self,
        rois: List[Optional[np.ndarray]],
    ) -> Tuple[float, Dict[str, Any]]:
        """
        MediaPipe Face Mesh landmark stability across contiguous frames.
        """
        if not self._load_mediapipe() or self._mp_face_mesh is None:
            return 0.5, {
                "landmark_available": False,
                "mean_landmark_jitter": None,
            }

        valid_idx = [i for i, crop in enumerate(rois) if crop is not None]
        if len(valid_idx) < _LM_MIN_FRAMES:
            return 0.5, {
                "landmark_available": False,
                "mean_landmark_jitter": None,
            }

        landmarks_by_idx: Dict[int, np.ndarray] = {}
        for i in valid_idx:
            crop = rois[i]
            if crop is None:
                continue
            rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            results = self._mp_face_mesh.process(rgb_crop)
            if results.multi_face_landmarks:
                lms = results.multi_face_landmarks[0].landmark
                h, w = crop.shape[:2]
                pts = np.array(
                    [[lm.x * w, lm.y * h] for lm in lms],
                    dtype=np.float32,
                )
                landmarks_by_idx[i] = pts

        jitters: List[float] = []
        for k in range(len(valid_idx) - 1):
            i0, i1 = valid_idx[k], valid_idx[k + 1]
            frame_gap = i1 - i0
            if frame_gap > _LM_MAX_FRAME_GAP:
                continue

            lm0 = landmarks_by_idx.get(i0)
            lm1 = landmarks_by_idx.get(i1)
            if lm0 is None or lm1 is None:
                continue

            displacement = np.sqrt(np.sum((lm1 - lm0) ** 2, axis=1)) / float(frame_gap)
            jitters.append(float(np.mean(displacement)))

        if not jitters:
            return 0.5, {
                "landmark_available": False,
                "mean_landmark_jitter": None,
            }

        mean_jitter = float(np.mean(jitters))
        score = float(np.clip(mean_jitter / (2.0 * _LM_JITTER_THRESH), 0.0, 1.0))

        return score, {
            "landmark_available": True,
            "mean_landmark_jitter": round(mean_jitter, 4),
        }

    # ----------------------------------------------------------------
    # Timestamp Resolution Helper
    # ----------------------------------------------------------------

    @staticmethod
    def _resolve_timestamps(
        raw_timestamps: List[float],
        n_frames: int,
        fallback_fps: float = _REF_FPS,
    ) -> List[float]:
        """Return per-frame timestamps of length n_frames, synthesizing monotonic
        timestamps from fallback_fps only when missing or too short."""
        if raw_timestamps and len(raw_timestamps) >= n_frames:
            return [float(t) for t in raw_timestamps[:n_frames]]
        fps = fallback_fps if fallback_fps and fallback_fps > 0 else _REF_FPS
        return [round(i / fps, 6) for i in range(n_frames)]

    # ----------------------------------------------------------------
    # Signal 3: Temporal Pixel Difference
    # ----------------------------------------------------------------

    def _temporal_diff_score(
        self,
        rois: List[Optional[np.ndarray]],
        timestamps: List[float],
        max_dt: float = _MAX_DT_FACE_S,
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Pixel-level frame-to-frame absolute difference normalized by actual
        elapsed timestamp delta (scaled to 30fps step units) so varying source
        frame rates remain directly comparable.
        """
        valid_idx = [i for i, crop in enumerate(rois) if crop is not None]
        if len(valid_idx) < 2:
            return 0.5, {"mean_frame_diff": None}

        diffs: List[float] = []
        for k in range(len(valid_idx) - 1):
            i0, i1 = valid_idx[k], valid_idx[k + 1]
            dt = float(timestamps[i1] - timestamps[i0])
            if dt <= 1e-4 or dt > max_dt:
                continue
            eff_gap = max(dt * _REF_FPS, 1e-3)

            f0 = rois[i0].astype(np.float32) / 255.0  # type: ignore[union-attr]
            f1 = rois[i1].astype(np.float32) / 255.0  # type: ignore[union-attr]

            diff_val = float(np.mean(np.abs(f1 - f0))) / eff_gap
            diffs.append(diff_val)

        if not diffs:
            return 0.5, {"mean_frame_diff": None}

        mean_diff = float(np.mean(diffs))
        score = float(np.clip(mean_diff / (2.0 * _TD_DIFF_THRESH), 0.0, 1.0))

        return score, {"mean_frame_diff": round(mean_diff, 6)}

    # ----------------------------------------------------------------
    # Per-frame score builder
    # ----------------------------------------------------------------

    def _build_frame_scores(
        self,
        rois: List[Optional[np.ndarray]],
        timestamps: List[float],
        global_score: float,
        n_frames: int,
    ) -> List[float]:
        """
        Per-frame temporal-diff score (time-normalized) blended with global score.
        Frame 0 uses global_score.
        """
        scores: List[float] = [round(global_score, 4)]
        for i in range(1, n_frames):
            prev_crop = rois[i - 1]
            curr_crop = rois[i]

            if prev_crop is None or curr_crop is None:
                scores.append(round(global_score, 4))
                continue

            dt = float(timestamps[i] - timestamps[i - 1])
            eff_gap = max(dt * _REF_FPS, 1e-3) if dt > 1e-4 else 1.0

            prev = prev_crop.astype(np.float32) / 255.0
            curr = curr_crop.astype(np.float32) / 255.0

            d = float(np.mean(np.abs(curr - prev))) / eff_gap
            s = float(np.clip(d / (2.0 * _TD_DIFF_THRESH), 0.0, 1.0))
            scores.append(round(0.5 * s + 0.5 * global_score, 4))

        return scores

    # ----------------------------------------------------------------
    # Core analysis (implements BaseAgent.analyze)
    # ----------------------------------------------------------------

    def analyze(self, data: PreprocessedData) -> AgentResult:
        """
        Run temporal consistency analysis on continuous face ROIs, or fall back
        to full_frames_224 (optical-flow + temporal-diff only) when < 2 valid
        faces are detected.
        """
        raw_crops: List[Optional[np.ndarray]] = []
        timestamps: List[float] = []

        if data.face_rois:
            raw_crops = list(data.face_rois)
            timestamps = list(data.temporal_timestamps or data.timestamps)
        elif data.face_crops_224:
            mask = data.face_detected_mask or [True] * len(data.face_crops_224)
            raw_crops = [
                crop if is_face else None
                for crop, is_face in zip(data.face_crops_224, mask)
            ]
            timestamps = list(data.timestamps or data.temporal_timestamps)

        rois = self._normalize_rois(raw_crops) if raw_crops else []
        valid_cnt = sum(1 for crop in rois if crop is not None)
        full_frame_fallback = False

        if valid_cnt < 2:
            if data.full_frames_224 and len(data.full_frames_224) >= 2:
                rois = self._normalize_rois(list(data.full_frames_224))
                valid_cnt = sum(1 for crop in rois if crop is not None)
                timestamps = list(data.timestamps or data.temporal_timestamps)
                full_frame_fallback = True
            else:
                reason = "insufficient_valid_faces" if raw_crops else "no_frames_for_temporal"
                return AgentResult(
                    agent_name=self.name,
                    score=0.5,
                    confidence=0.0,
                    skipped=True,
                    skip_reason=reason,
                )

        if valid_cnt < 2:
            return AgentResult(
                agent_name=self.name,
                score=0.5,
                confidence=0.0,
                skipped=True,
                skip_reason="insufficient_valid_faces",
            )

        n_frames = len(rois)
        fallback_fps = (
            getattr(data, "effective_fps", 0.0)
            or getattr(data, "fps", 0.0)
            or _REF_FPS
        )
        ts = self._resolve_timestamps(timestamps, n_frames, fallback_fps=float(fallback_fps))
        max_dt = _MAX_DT_FULL_S if full_frame_fallback else _MAX_DT_FACE_S

        mode_tag = "full_frame_fallback" if full_frame_fallback else "face_roi"
        logger.info(
            f"[{self.name}] Running ({mode_tag}) on {n_frames} frames | valid={valid_cnt}"
        )

        # Signal 1: Optical Flow
        flow_score, flow_meta = self._optical_flow_score(rois, ts, max_dt=max_dt)
        logger.debug(f"[{self.name}] optical_flow_score={flow_score:.4f}")

        # Signal 2: Landmark Jitter (skipped entirely in full-frame fallback mode)
        if full_frame_fallback:
            lm_score = 0.5
            lm_meta: Dict[str, Any] = {
                "landmark_available": False,
                "mean_landmark_jitter": None,
            }
        else:
            lm_score, lm_meta = self._landmark_jitter_score(rois)
            logger.debug(f"[{self.name}] landmark_score={lm_score:.4f}")

        # Signal 3: Temporal Diff
        td_score, td_meta = self._temporal_diff_score(rois, ts, max_dt=max_dt)
        logger.debug(f"[{self.name}] temporal_diff_score={td_score:.4f}")

        # Weighted fusion (redistribute weight if a signal was unavailable)
        flow_ok = bool(flow_meta.get("optical_flow_available", False))
        lm_ok   = bool(lm_meta.get("landmark_available", False))
        td_ok   = td_meta.get("mean_frame_diff") is not None

        if full_frame_fallback and self._fallback_flow_only:
            w_flow = 1.0 if flow_ok else 0.0
            w_lm   = 0.0
            w_td   = 0.0
        else:
            w_flow = self._w_flow if flow_ok else 0.0
            w_lm   = self._w_lm   if lm_ok   else 0.0
            w_td   = self._w_td   if td_ok   else 0.0

        total_w = w_flow + w_lm + w_td
        if total_w < 1e-6:
            final_score = 0.5
        else:
            final_score = (
                w_flow * flow_score +
                w_lm   * lm_score   +
                w_td   * td_score
            ) / total_w

        final_score = float(np.clip(final_score, 0.0, 1.0))

        # Confidence: full-frame fallback uses dedicated non-face confidence
        if full_frame_fallback:
            n_fb_signals = int(flow_ok) + (0 if self._fallback_flow_only else int(td_ok))
            if n_fb_signals >= 2:
                confidence = 0.55
            elif n_fb_signals == 1:
                confidence = 0.50
            else:
                confidence = 0.0
        else:
            n_signals = int(flow_ok) + int(lm_ok) + int(td_ok)
            signal_conf = 0.60 + max(0, n_signals - 1) * 0.15
            face_ratio = valid_cnt / max(n_frames, 1)
            confidence = float(np.clip(signal_conf * (0.5 + 0.5 * face_ratio), 0.0, 1.0))

        # Frame-level scores & aligned timestamps
        frame_scores = self._build_frame_scores(rois, ts, final_score, n_frames)
        aligned_ts = list(ts[: len(frame_scores)])

        # Anomaly flags
        flags: List[str] = []
        if full_frame_fallback:
            flags.append("full_frame_fallback")
        if flow_score > _SCORE_FLAG_THRESH and flow_ok:
            flags.append("motion_inconsistency")
        if lm_score > _SCORE_FLAG_THRESH and lm_ok:
            flags.append("landmark_jitter")
        if td_score > _SCORE_FLAG_THRESH and td_ok and not (full_frame_fallback and self._fallback_flow_only):
            flags.append("temporal_discontinuity")
        if not full_frame_fallback and valid_cnt < _LM_MIN_FRAMES:
            flags.append("insufficient_frames")

        meta = TemporalMetadata(
            n_frames=n_frames,
            valid_frames=valid_cnt,
            full_frame_fallback=full_frame_fallback,
            optical_flow_score=round(flow_score, 4),
            landmark_score=round(lm_score, 4),
            temporal_diff_score=round(td_score, 4),
            mean_flow_magnitude=flow_meta.get("mean_flow_magnitude"),
            flow_variance=flow_meta.get("flow_variance"),
            mean_landmark_jitter=lm_meta.get("mean_landmark_jitter"),
            mean_frame_diff=td_meta.get("mean_frame_diff"),
            optical_flow_available=flow_ok,
            landmark_available=lm_ok,
        )

        return AgentResult(
            agent_name=self.name,
            score=final_score,
            confidence=confidence,
            frame_scores=frame_scores,
            frame_timestamps=aligned_ts,
            flags=flags,
            metadata=vars(meta),
        )


# ====================================================================
# CLI Smoke Test (python agents/temporal_agent.py)
# ====================================================================

if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stdout, level="DEBUG")

    print("\n── TemporalAgent Smoke Test ─────────────────────────────")

    agent = TemporalAgent()
    n = 10
    timestamps = [round(i / 30.0, 3) for i in range(n)]

    # Test 1: Smooth motion (small perturbations)
    print(f"\n[1] Running with {n} frames — smooth motion (expect low score) ...")
    rng = np.random.default_rng(42)
    base = rng.integers(100, 200, (224, 224, 3), dtype=np.uint8)
    crops_smooth = [
        np.clip(
            base.astype(np.int16) + rng.integers(-4, 5, (224, 224, 3)),
            0,
            255,
        ).astype(np.uint8)
        for _ in range(n)
    ]
    data_smooth = PreprocessedData(
        face_rois=crops_smooth,
        temporal_timestamps=timestamps,
        total_temporal_frames=n,
        total_sampled_frames=n,
    )
    r1 = agent.run(data_smooth)

    print("\n── AgentResult ───────────────────────────────────────────────")
    print(f"  agent_name       : {r1.agent_name}")
    print(f"  score            : {r1.score:.4f}")
    print(f"  confidence       : {r1.confidence:.4f}")
    print(f"  label            : {r1.label}")
    print(f"  frame_scores     : {[round(s, 3) for s in r1.frame_scores]}")
    print(f"  frame_timestamps : {r1.frame_timestamps}")
    print(f"  flags            : {r1.flags}")
    print(f"  skipped          : {r1.skipped}")
    print(f"  error            : {r1.error}")
    print(f"  inference_time_s : {r1.inference_time_s:.3f}s")
    print(f"  is_valid         : {r1.is_valid}")
    print("\n── Metadata ──────────────────────────────────────────────────")
    for k, v in r1.metadata.items():
        print(f"  {k:<30} : {v}")

    # Test 2: Jittery motion (random frames + varying ROI sizes)
    print(f"\n[2] Running with {n} frames — jittery / random (expect higher score) ...")
    crops_jittery = [
        rng.integers(0, 255, (220 + (i % 3) * 4, 220 + (i % 2) * 6, 3), dtype=np.uint8)
        for i in range(n)
    ]
    data_jittery = PreprocessedData(
        face_rois=crops_jittery,
        temporal_timestamps=timestamps,
        total_temporal_frames=n,
        total_sampled_frames=n,
    )
    r2 = agent.run(data_jittery)
    print(f"  score={r2.score:.4f} | flags={r2.flags}")
    assert r2.score > r1.score, "Jittery score should be > smooth score!"
    print("  ✅ jittery > smooth confirmed")

    # Test 3: Empty frames (expect skip)
    print("\n[3] Empty crops test (expect skip) ...")
    data_empty = PreprocessedData(
        face_rois=[],
        temporal_timestamps=[],
        total_temporal_frames=0,
        total_sampled_frames=0,
    )
    r3 = agent.run(data_empty)
    assert r3.skipped, "Expected skipped=True for empty data"
    print(
        f"  skipped={r3.skipped}, error='{r3.error}', skip_reason='{r3.skip_reason}'  ✅"
    )

    print("\n✅ temporal_agent.py smoke test passed\n")

