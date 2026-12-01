from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import scipy.signal
from loguru import logger

warnings.filterwarnings("ignore", category=UserWarning)

from agents.base_agent import AgentResult, BaseAgent
from core.preprocessor import PreprocessedData

_transformers_ok: bool = False
_mediapipe_ok:    bool = False
_librosa_ok:      bool = False

try:
    import librosa
    _librosa_ok = True
except ImportError:
    pass

try:
    import mediapipe as mp
    _mediapipe_ok = True
except ImportError:
    pass

try:
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    _transformers_ok = True
except (ImportError, RuntimeError):
    pass


_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"

_WAV2VEC_MODEL    = "facebook/wav2vec2-base-960h"
_SAMPLE_RATE      = 16_000
_WAV2VEC_STRIDE_S = 0.020
_MIN_AUDIO_S      = 0.5
_MAX_LAG_FRAMES   = 4
_MISMATCH_THRESHOLD = 0.45

_RMS_MAX_SEARCH_S   = 1.0
_RMS_MIN_RUN_S      = 2.0
_RMS_MAX_GAP_FRAMES = 3
_RMS_MIN_PEAK       = 0.15
_MAX_CONFIDENCE     = 0.85

VS_SILENCE  = "SILENCE"
VS_BILABIAL = "BILABIAL"
VS_OPEN     = "OPEN"
VS_ROUNDED  = "ROUNDED"
VS_SPREAD   = "SPREAD"
VS_OTHER    = "OTHER"

_CHAR_TO_VISEME: dict[str, str] = {
    "B": VS_BILABIAL, "P": VS_BILABIAL, "M": VS_BILABIAL,
    "A": VS_OPEN,
    "O": VS_ROUNDED, "U": VS_ROUNDED, "W": VS_ROUNDED,
    "I": VS_SPREAD,  "E": VS_SPREAD,  "Y": VS_SPREAD,
    "|": VS_SILENCE, " ": VS_SILENCE,
}

_VISEME_MAR: dict[str, tuple[float, float]] = {
    VS_SILENCE:  (0.00, 0.08),
    VS_BILABIAL: (0.00, 0.06),
    VS_OPEN:     (0.22, 1.00),
    VS_ROUNDED:  (0.08, 0.28),
    VS_SPREAD:   (0.04, 0.20),
    VS_OTHER:    (0.00, 1.00),
}

_VISEME_CPR_MIN: dict[str, float] = {
    VS_SPREAD: 0.42,
    VS_ROUNDED: 0.0,
}

_LM_UPPER_LIP  = 13
_LM_LOWER_LIP  = 14
_LM_LEFT_CRN   = 61
_LM_RIGHT_CRN  = 291
_LM_FACE_LEFT  = 234
_LM_FACE_RIGHT = 454

_W_PV   = 0.40
_W_GEO  = 0.40
_W_RMS  = 0.20

_SUSPICIOUS_THRESHOLD = 0.50
_FAKE_THRESHOLD       = 0.65


def _ensure_16k_mono(waveform: np.ndarray, src_sr: int) -> np.ndarray:
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=0)
    waveform = waveform.astype(np.float32)
    if src_sr != _SAMPLE_RATE:
        if _librosa_ok:
            waveform = librosa.resample(waveform, orig_sr=src_sr,
                                        target_sr=_SAMPLE_RATE)
        else:
            ratio = _SAMPLE_RATE / src_sr
            new_len = int(len(waveform) * ratio)
            waveform = scipy.signal.resample(waveform, new_len)
    return waveform


def _rms_envelope(waveform: np.ndarray,
                  hop_length: int = 512) -> np.ndarray:
    n_frames = len(waveform) // hop_length
    env = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        chunk = waveform[i * hop_length: (i + 1) * hop_length]
        env[i] = float(np.sqrt(np.mean(chunk ** 2) + 1e-9))
    return env


def _char_to_viseme(ch: str) -> str:
    return _CHAR_TO_VISEME.get(ch.upper(), VS_OTHER)


def _extract_lip_geometry(
    face_mesh,
    bgr_frame: np.ndarray,
) -> Optional[tuple[float, float]]:
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)
    if not result.multi_face_landmarks:
        return None

    lm = result.multi_face_landmarks[0].landmark
    h, w = bgr_frame.shape[:2]

    def pt(idx: int) -> np.ndarray:
        l = lm[idx]
        return np.array([l.x * w, l.y * h])

    upper    = pt(_LM_UPPER_LIP)
    lower    = pt(_LM_LOWER_LIP)
    left_c   = pt(_LM_LEFT_CRN)
    right_c  = pt(_LM_RIGHT_CRN)
    face_l   = pt(_LM_FACE_LEFT)
    face_r   = pt(_LM_FACE_RIGHT)

    mouth_h  = float(np.linalg.norm(upper - lower))
    mouth_w  = float(np.linalg.norm(left_c - right_c)) + 1e-6
    face_w   = float(np.linalg.norm(face_l - face_r))  + 1e-6

    mar = mouth_h / mouth_w
    cpr = mouth_w / face_w

    return float(mar), float(cpr)


def _geometry_matches_viseme(mar: float, cpr: float, viseme: str) -> bool:
    lo, hi = _VISEME_MAR.get(viseme, (0.0, 1.0))
    mar_ok = lo <= mar <= hi

    cpr_min = _VISEME_CPR_MIN.get(viseme, 0.0)
    cpr_ok  = cpr >= cpr_min

    return mar_ok and cpr_ok


class AudioSyncAgent(BaseAgent):

    name = "audio"

    _W_PV  = _W_PV
    _W_GEO = _W_GEO
    _W_RMS = _W_RMS

    def __init__(self, config_path: Optional[Path] = None) -> None:
        if config_path:
            super().__init__(config_path)
        else:
            super().__init__()

        self._w_pv  = float(self._get_cfg("weight_pv",  self._W_PV))
        self._w_geo = float(self._get_cfg("weight_geo", self._W_GEO))
        self._w_rms = float(self._get_cfg("weight_rms", self._W_RMS))

        self._wav2vec_processor: Optional[object] = None
        self._wav2vec_model:     Optional[object] = None
        self._face_mesh:         Optional[object] = None
        self._wav2vec_available  = False
        self._mediapipe_available = False
        self._rms_runs_used: int  = 0
        self._rms_informative: bool = False

        logger.info(
            f"[audio_sync] AudioSyncAgent initialized | "
            f"w_pv={self._w_pv} w_geo={self._w_geo} w_rms={self._w_rms}"
        )

    @property
    def weight(self) -> float:
        return float(self._cfg.get("weight", 0.20))

    def _load_wav2vec(self) -> bool:
        if self._wav2vec_model is not None:
            return True
        if not _transformers_ok:
            logger.warning("[audio_sync] transformers not installed — "
                           "phoneme signal unavailable")
            return False
        try:
            logger.info(f"[audio_sync] Loading {_WAV2VEC_MODEL} ...")
            self._wav2vec_processor = Wav2Vec2Processor.from_pretrained(
                _WAV2VEC_MODEL)
            self._wav2vec_model = Wav2Vec2ForCTC.from_pretrained(
                _WAV2VEC_MODEL)
            self._wav2vec_model.eval()
            self._wav2vec_available = True
            logger.debug("[audio_sync] Wav2Vec2 loaded → cpu")
            return True
        except Exception as exc:
            logger.warning(f"[audio_sync] Wav2Vec2 load failed: {exc}")
            return False

    def _load_mediapipe(self) -> bool:
        if self._face_mesh is not None:
            return True
        if not _mediapipe_ok:
            logger.warning("[audio_sync] mediapipe not installed — "
                           "geometry signal unavailable")
            return False
        try:
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
            )
            self._mediapipe_available = True
            logger.debug("[audio_sync] MediaPipe FaceMesh loaded.")
            return True
        except Exception as exc:
            logger.warning(f"[audio_sync] MediaPipe load failed: {exc}")
            return False

    def _phoneme_viseme_score(
        self,
        waveform: np.ndarray,
        frames: list[np.ndarray],
        frame_timestamps: list[float],
        geo_per_frame: list = None,
    ) -> tuple[float, bool, float]:
        if not self._load_wav2vec():
            return 0.5, False, 0.0
        if not self._load_mediapipe():
            return 0.5, False, 0.0

        try:
            import torch
            inputs = self._wav2vec_processor(
                waveform,
                sampling_rate=_SAMPLE_RATE,
                return_tensors="pt",
                padding=True,
            )
            with torch.no_grad():
                logits = self._wav2vec_model(**inputs).logits
            logits_np  = logits[0].cpu().numpy()
            audio_len_s = len(waveform) / _SAMPLE_RATE

            vocab = self._wav2vec_processor.tokenizer.get_vocab()
            id2ch = {v: k for k, v in vocab.items()}

            pred_ids   = np.argmax(logits_np, axis=-1)
            frame_dur  = audio_len_s / max(len(logits_np), 1)

            char_timeline: list[tuple[str, float, float]] = []
            prev_id = -1
            for fi, pid in enumerate(pred_ids):
                t = fi * frame_dur
                ch = id2ch.get(int(pid), "?")
                if ch == "<pad>":
                    prev_id = pid
                    continue
                if pid != prev_id:
                    char_timeline.append((ch, t, t + frame_dur))
                    prev_id = pid
                elif char_timeline:
                    char_timeline[-1] = (
                        char_timeline[-1][0],
                        char_timeline[-1][1],
                        t + frame_dur,
                    )
        except Exception as exc:
            logger.warning(f"[audio_sync] Wav2Vec inference error: {exc}")
            return 0.5, False, 0.0

        mismatches = 0
        checked    = 0

        for fi, (frame, ts) in enumerate(zip(frames, frame_timestamps)):
            if frame is None:
                continue
            active_viseme = VS_OTHER
            for ch, t0, t1 in char_timeline:
                if t0 <= ts < t1:
                    active_viseme = _char_to_viseme(ch)
                    break

            if active_viseme == VS_OTHER:
                continue

            geo = geo_per_frame[fi] if (geo_per_frame and fi < len(geo_per_frame)) else None
            if geo is None:
                continue

            mar, cpr = geo
            match = _geometry_matches_viseme(mar, cpr, active_viseme)
            if not match:
                mismatches += 1
            checked += 1

        if checked == 0:
            return 0.5, False, 0.0

        mismatch_rate = mismatches / checked
        score   = float(np.clip(mismatch_rate / _MISMATCH_THRESHOLD, 0.0, 1.0))
        flagged = mismatch_rate >= _MISMATCH_THRESHOLD

        return score, flagged, mismatch_rate

    def _geometry_consistency_score(
        self,
        mars: list[float],
    ) -> tuple[float, bool]:
        if len(mars) < 3:
            return 0.5, False
        mar_arr   = np.array(mars)
        mar_deltas = np.abs(np.diff(mar_arr))
        cv_mar    = float(mar_deltas.std() / (mar_deltas.mean() + 1e-6))

        score   = float(np.clip(cv_mar / 2.0, 0.0, 1.0))
        flagged = cv_mar > 1.0

        return score, flagged

    def _rms_sync_score(
        self,
        waveform: np.ndarray,
        mars: list[Optional[float]],
        fps: float = 25.0,
    ) -> tuple[float, bool, int]:
        valid_mars = [m for m in mars if m is not None]
        if len(valid_mars) < 4:
            self._rms_runs_used = 0
            self._rms_informative = False
            return 0.5, False, 0

        env = _rms_envelope(waveform)
        env_hop_s = 512 / _SAMPLE_RATE
        env_t = np.arange(len(env)) * env_hop_s

        # 3. Bridge gaps of <= _RMS_MAX_GAP_FRAMES consecutive missing frames
        bridged = list(mars)
        valid_idx = [i for i, m in enumerate(mars) if m is not None]
        for k in range(len(valid_idx) - 1):
            i0, i1 = valid_idx[k], valid_idx[k + 1]
            gap = i1 - i0 - 1
            if 1 <= gap <= _RMS_MAX_GAP_FRAMES:
                v0, v1 = mars[i0], mars[i1]
                for step, idx in enumerate(range(i0 + 1, i1), 1):
                    bridged[idx] = v0 + (v1 - v0) * (step / (gap + 1))

        # Split into runs of contiguous non-None
        runs: list[tuple[int, np.ndarray]] = []
        curr_start: Optional[int] = None
        curr_vals: list[float] = []
        for i, val in enumerate(bridged):
            if val is not None:
                if curr_start is None:
                    curr_start = i
                curr_vals.append(float(val))
            else:
                if curr_start is not None:
                    runs.append((curr_start, np.array(curr_vals, dtype=np.float32)))
                    curr_start = None
                    curr_vals = []
        if curr_start is not None:
            runs.append((curr_start, np.array(curr_vals, dtype=np.float32)))

        # 4. For each run lasting >= _RMS_MIN_RUN_S seconds
        min_frames = int(round(_RMS_MIN_RUN_S * fps))
        max_lag_steps = int(round(_RMS_MAX_SEARCH_S / env_hop_s))

        kept_lags: list[int] = []
        for start_idx, mar_run in runs:
            if len(mar_run) < min_frames:
                continue
            n_run = len(mar_run)
            t_run = (start_idx + np.arange(n_run)) / fps
            mask_env = (env_t >= t_run[0]) & (env_t <= t_run[-1])
            env_t_kept = env_t[mask_env]
            env_kept = env[mask_env]
            if len(env_t_kept) < 4:
                continue
            mouth_rs = np.interp(env_t_kept, t_run, mar_run)
            a = env_kept
            if mouth_rs.std() < 1e-6 or a.std() < 1e-6:
                continue
            mouth_z = (mouth_rs - mouth_rs.mean()) / mouth_rs.std()
            a_z = (a - a.mean()) / a.std()

            corr = scipy.signal.correlate(mouth_z, a_z, mode="full") / len(a_z)
            lags = scipy.signal.correlation_lags(len(mouth_z), len(a_z), mode="full")
            mask_window = np.abs(lags) <= max_lag_steps
            corr_win = corr[mask_window]
            lags_win = lags[mask_window]
            if len(corr_win) == 0:
                continue
            best_idx = int(np.argmax(corr_win))
            peak_corr = float(corr_win[best_idx])
            best_lag = int(lags_win[best_idx])
            if peak_corr >= _RMS_MIN_PEAK:
                kept_lags.append(best_lag)

        # 5. Keep runs with peak_corr >= _RMS_MIN_PEAK. If none -> return (0.5, False, 0)
        if not kept_lags:
            self._rms_runs_used = 0
            self._rms_informative = False
            return 0.5, False, 0

        # 6. lag_env = median of kept lags; lag_s = abs(lag_env)*env_hop_s; lag_frames = int(round(lag_s * fps))
        lag_env = float(np.median(kept_lags))
        lag_s = abs(lag_env) * env_hop_s
        lag_frames = int(round(lag_s * fps))

        # 7. score = clip(lag_frames/(_MAX_LAG_FRAMES+1),0,1); flagged = lag_frames > _MAX_LAG_FRAMES
        score = float(np.clip(lag_frames / (_MAX_LAG_FRAMES + 1), 0.0, 1.0))
        flagged = lag_frames > _MAX_LAG_FRAMES
        self._rms_runs_used = len(kept_lags)
        self._rms_informative = True

        return score, flagged, lag_frames

    def analyze(self, data: PreprocessedData) -> AgentResult:
        waveform  = getattr(data, "audio_array",  None)
        src_sr    = getattr(data, "audio_sr", _SAMPLE_RATE)
        has_audio = getattr(data, "has_audio", waveform is not None)

        if not has_audio or waveform is None or len(waveform) == 0:
            return AgentResult(
                agent_name=self.name,
                score=0.5,
                skipped=True,
                skip_reason="no_audio_track",
            )

        waveform = _ensure_16k_mono(np.asarray(waveform), src_sr)
        audio_len_s = len(waveform) / _SAMPLE_RATE

        if audio_len_s < _MIN_AUDIO_S:
            return AgentResult(
                agent_name=self.name,
                score=0.5,
                skipped=True,
                skip_reason="audio_too_short",
            )

        frames = (getattr(data, "face_rois", None)
                  or getattr(data, "lip_crops", None)
                  or data.raw_frames)
        if not frames:
            return AgentResult(
                agent_name=self.name,
                score=0.5,
                skipped=True,
                skip_reason="no_frames_available",
            )

        ts_source = (
            data.temporal_timestamps
            if data.temporal_timestamps is not None
            else data.timestamps
        )
        frame_timestamps = list(ts_source[: len(frames)]) if ts_source else \
                           [i / 25.0 for i in range(len(frames))]

        logger.info(
            f"[audio_sync] Running on {len(frames)} frames | "
            f"audio={audio_len_s:.2f}s"
        )

        flags_set: set[str] = set()

        self._load_mediapipe()
        geo_per_frame = []
        for frame in frames:
            if frame is None:
                geo_per_frame.append(None)
                continue
            f = frame if frame.dtype == np.uint8 else np.clip(frame * 255, 0, 255).astype(np.uint8)
            if f.ndim == 2:
                f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
            geo_per_frame.append(_extract_lip_geometry(self._face_mesh, f) if self._mediapipe_available else None)

        mars_full  = [g[0] if g is not None else None for g in geo_per_frame]
        mars_valid = [m for m in mars_full if m is not None]

        # A2: Skip when face geometry is insufficient
        n_geo = len(mars_valid)
        coverage = n_geo / len(frames) if frames else 0.0
        if n_geo < 30 or coverage < 0.20:
            return AgentResult(
                agent_name=self.name,
                score=0.5,
                skipped=True,
                skip_reason="insufficient_face_coverage",
                metadata={
                    "phoneme_viseme_score"  : 0.5,
                    "geometry_score"        : 0.5,
                    "rms_sync_score"        : 0.5,
                    "geometry_coverage"     : round(coverage, 4),
                    "n_geo"                 : n_geo,
                    "n_active"              : 0,
                    "rms_runs_used"         : 0,
                    "rms_informative"       : False,
                },
            )

        s1, flag_pv, mismatch_rate = self._phoneme_viseme_score(
            waveform, frames, frame_timestamps, geo_per_frame
        )
        if flag_pv:
            flags_set.add("phoneme_viseme_mismatch")
        logger.debug(f"[audio_sync] phoneme_viseme_score={s1:.4f} "
                     f"mismatch_rate={mismatch_rate:.4f}")

        s2, flag_geo = self._geometry_consistency_score(mars_valid)
        if flag_geo:
            flags_set.add("lip_geometry_erratic")
        logger.debug(f"[audio_sync] geometry_score={s2:.4f}")

        fps_est = len(frames) / max(audio_len_s, 1.0)
        fps_val = float(getattr(data, "effective_fps", 0) or fps_est)
        s3, flag_rms, lag_frames = self._rms_sync_score(
            waveform, mars_full, fps=fps_val
        )
        if flag_rms:
            flags_set.add("audio_visual_lag")
        logger.debug(f"[audio_sync] rms_sync_score={s3:.4f} lag_frames={lag_frames}")

        overall_score = float(np.clip(
            self._w_pv * s1 + self._w_geo * s2 + self._w_rms * s3,
            0.0, 1.0,
        ))

        if overall_score >= _FAKE_THRESHOLD:
            flags_set.add("sync_anomaly_high")

        # A3: Honest confidence
        n_active = sum([
            self._wav2vec_available,
            self._mediapipe_available,
            True,
        ])
        base = float(np.clip(0.4 + 0.2 * n_active, 0.0, 1.0))
        confidence = base * float(np.clip(coverage / 0.6, 0.0, 1.0))
        confidence = min(confidence, _MAX_CONFIDENCE)
        confidence = max(confidence, 0.20)

        frame_scores   = [overall_score] * len(frames)
        aligned_ts     = (
            list(ts_source[: len(frame_scores)])
            if ts_source and len(ts_source) >= len(frame_scores)
            else []
        )

        return AgentResult(
            agent_name       = self.name,
            score            = overall_score,
            confidence       = confidence,
            frame_scores     = frame_scores,
            frame_timestamps = aligned_ts,
            flags            = sorted(flags_set),
            metadata         = {
                "audio_len_s"           : round(audio_len_s, 3),
                "n_frames"              : len(frames),
                "n_active"              : n_active,
                "phoneme_viseme_score"  : round(s1, 4),
                "geometry_score"        : round(s2, 4),
                "rms_sync_score"        : round(s3, 4),
                "mismatch_rate"         : round(mismatch_rate, 4),
                "lag_frames"            : lag_frames,
                "wav2vec_available"     : self._wav2vec_available,
                "mediapipe_available"   : self._mediapipe_available,
                "rms_available"         : True,
                "geometry_coverage"     : round(coverage, 4),
                "rms_runs_used"         : self._rms_runs_used,
                "rms_informative"       : self._rms_informative,
            },
        )


if __name__ == "__main__":
    print("\n── AudioSyncAgent Smoke Test ─────────────────────────────")

    agent = AudioSyncAgent()
    rng   = np.random.default_rng(42)

    def _make_face(rng_: np.random.Generator,
                   mar_target: float,
                   size: int = 128) -> np.ndarray:
        img = np.full((size, size, 3), 180, dtype=np.uint8)
        cx, cy = size // 2, size // 2
        mouth_h = max(2, int(mar_target * size * 0.4))
        mouth_w = max(8, size // 5)
        cv2.ellipse(img, (cx, cy + size // 6),
                    (mouth_w, mouth_h), 0, 0, 360,
                    (60, 40, 40), -1)
        return img

    def _make_data(
        waveform: Optional[np.ndarray],
        mars_sequence: list[Optional[float]],
        sr: int = _SAMPLE_RATE,
    ) -> PreprocessedData:
        n = len(mars_sequence)
        ts = [round(i * 0.04, 4) for i in range(n)]
        crops = [_make_face(rng, m if m is not None else 0.1) for m in mars_sequence]
        data  = PreprocessedData(
            face_rois              = crops,
            raw_frames             = crops,
            timestamps             = ts,
            temporal_timestamps    = ts,
            total_temporal_frames  = n,
            total_sampled_frames   = n,
        )
        data.audio_array = waveform
        data.audio_sr    = sr
        data.has_audio   = waveform is not None
        return data

    print("\n[1] RMS sync test — audio aligned with mouth (4s signal, expect lag<=1, not flagged) ...")
    t = np.linspace(0, 4.0, _SAMPLE_RATE * 4)
    mod = np.clip(np.sin(2 * np.pi * 0.8 * t), 0, 1) * (1.0 + 0.5 * np.sin(2 * np.pi * 0.2 * t))
    audio_synced = (mod * 0.8 + rng.normal(0, 0.05, len(mod))).astype(np.float32)

    t_frames = np.linspace(0, 4.0, 100)
    mars_synced = (np.clip(np.sin(2 * np.pi * 0.8 * t_frames), 0, 1) * (1.0 + 0.5 * np.sin(2 * np.pi * 0.2 * t_frames))).tolist()

    s3_sync, flag_sync, lag_sync = agent._rms_sync_score(
        audio_synced, mars_synced, fps=25.0)
    print(f"  rms_sync_score={s3_sync:.4f} | lag_frames={lag_sync} | flagged={flag_sync} | runs={agent._rms_runs_used}")
    assert not flag_sync and lag_sync <= 1, f"synced audio should have lag<=1, got {lag_sync}"
    print("  ✅ sync test passed")

    print("\n[2] RMS desync test — audio shifted 8 frames (expect flag=True, lag~8) ...")
    shift_samples = int(8 * _SAMPLE_RATE / 25)
    audio_desync  = np.roll(audio_synced, shift_samples)
    s3_desync, flag_desync, lag_desync = agent._rms_sync_score(
        audio_desync, mars_synced, fps=25.0)
    print(f"  rms_sync_score={s3_desync:.4f} | lag_frames={lag_desync} | flagged={flag_desync}")
    assert flag_desync and abs(lag_desync - 8) <= 2, f"desync test failed, got lag={lag_desync}"
    print(f"  ✅ desync flagged True with lag={lag_desync} frames confirmed")

    print("\n[3] Uncorrelated random mouth and audio (expect 0.5, False, 0) ...")
    rng_rand = np.random.default_rng(13)
    audio_rand = rng_rand.normal(0, 0.5, len(audio_synced)).astype(np.float32)
    mars_rand = rng_rand.uniform(0.1, 0.9, 100).tolist()
    s3_rand, flag_rand, lag_rand = agent._rms_sync_score(
        audio_rand, mars_rand, fps=25.0)
    print(f"  rms_sync_score={s3_rand:.4f} | lag_frames={lag_rand} | flagged={flag_rand} | inf={agent._rms_informative}")
    assert (s3_rand, flag_rand, lag_rand) == (0.5, False, 0), "random test must return (0.5, False, 0)"
    print("  ✅ uncorrelated random returns (0.5, False, 0)")

    print("\n[4] 50% None gaps in mars (expect no crash) ...")
    mars_gappy = list(mars_synced)
    for i in range(len(mars_gappy)):
        if i % 2 == 0:
            mars_gappy[i] = None
    s3_gap, flag_gap, lag_gap = agent._rms_sync_score(
        audio_synced, mars_gappy, fps=25.0)
    print(f"  rms_sync_score={s3_gap:.4f} | lag_frames={lag_gap} | flagged={flag_gap} | runs={agent._rms_runs_used}")
    print("  ✅ 50% None gaps handled without crashing")

    print("\n[5] Geometry consistency test ...")
    smooth_mars  = [0.1 + 0.05 * np.sin(i * 0.5) for i in range(20)]
    erratic_mars = [rng.uniform(0.0, 0.8) for _ in range(20)]
    s2_smooth,  _ = agent._geometry_consistency_score(smooth_mars)
    s2_erratic, _ = agent._geometry_consistency_score(erratic_mars)
    print(f"  smooth geometry score  = {s2_smooth:.4f}")
    print(f"  erratic geometry score = {s2_erratic:.4f}")
    assert s2_erratic >= s2_smooth
    print("  ✅ erratic >= smooth confirmed")

    print("\n[6] No audio test (expect skip) ...")
    data_noaudio = _make_data(None, [0.1] * 35)
    r6 = agent.run(data_noaudio)
    assert r6.skipped
    print(f"  skipped={r6.skipped}, skip_reason='{r6.skip_reason}'  ✅")

    print("\n[7] No frames test (expect skip) ...")
    data_noframes = _make_data(audio_synced, [])
    r7 = agent.run(data_noframes)
    assert r7.skipped
    print(f"  skipped={r7.skipped}, skip_reason='{r7.skip_reason}'  ✅")

    print("\n[8] Insufficient face coverage test (expect skip) ...")
    data_low_cov = _make_data(audio_synced, [0.1] * 5 + [None] * 50)
    r8 = agent.run(data_low_cov)
    assert r8.skipped and r8.skip_reason == "insufficient_face_coverage"
    print(f"  skipped={r8.skipped}, skip_reason='{r8.skip_reason}'  ✅")

    print("\n✅ audio_sync_agent.py smoke test passed\n")
    print("NOTE: Wav2Vec + full analyze() test requires real audio+video.")
    print("      Run python -m agents.audio_sync_agent after deploying.")
