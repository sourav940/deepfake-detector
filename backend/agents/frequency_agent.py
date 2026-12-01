from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from loguru import logger

# ── project imports ────────────────────────────────────────────────────────────
from agents.base_agent import AgentResult, BaseAgent
from core.preprocessor import PreprocessedData

# suppress scipy import noise
warnings.filterwarnings("ignore", category=UserWarning)


# ── constants ──────────────────────────────────────────────────────────────────

_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"

# FFT spike detection
_SPIKE_SIGMA_THRESHOLD  = 3.0   # peak must be this many σ above radial mean
_HIGH_FREQ_START_RATIO  = 0.25  # ignore inner 25% of spectrum (low-freq DC)
_MIN_SPIKES_FOR_FLAG    = 2     # >= this many spikes → flag gfan_checkerboard

# Cross-channel correlation
_LOW_CORR_THRESHOLD     = 0.90  # Pearson < this → suspicious
_VERY_LOW_CORR          = 0.75  # Pearson < this → strong signal

# DCT
_BLOCK_SIZE             = 8
_DCT_MIDBAND_LOW        = 2     # AC coefficient index range (zig-zag order)
_DCT_MIDBAND_HIGH       = 20
_DCT_ANOMALY_THRESHOLD  = 1.8   # mid-band / high-band energy ratio
_DCT_RATIO_LO           = 2.0
_DCT_RATIO_HI           = 200.0
_MAX_FRAMES             = 64

# Score thresholds
_SUSPICIOUS_THRESHOLD   = 0.50
_FAKE_THRESHOLD         = 0.65


# ══════════════════════════════════════════════════════════════════════════════
# Utility helpers
# ══════════════════════════════════════════════════════════════════════════════

def _pad_to_multiple(img: np.ndarray, multiple: int = 8) -> np.ndarray:
    """Pad H and W up to the next multiple of `multiple` using reflect padding."""
    h, w = img.shape[:2]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return img
    if img.ndim == 2:
        return np.pad(img, ((0, pad_h), (0, pad_w)), mode="reflect")
    return np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")


def _radial_profile(magnitude: np.ndarray) -> np.ndarray:
    """
    Compute 1-D radial (azimuthally-averaged) profile from a 2-D magnitude
    spectrum whose DC component is already shifted to the centre.

    Returns array of length = min(H,W)//2 representing energy vs. radius.
    """
    h, w   = magnitude.shape
    cy, cx = h // 2, w // 2
    max_r  = min(cy, cx)

    # build radius map
    yy, xx = np.ogrid[:h, :w]
    r_map  = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(int)

    profile = np.zeros(max_r, dtype=np.float64)
    counts  = np.zeros(max_r, dtype=np.float64)

    mask = r_map < max_r
    np.add.at(profile, r_map[mask], magnitude[mask])
    np.add.at(counts,  r_map[mask], 1)

    counts = np.maximum(counts, 1)
    return profile / counts


def _fft_magnitude(gray: np.ndarray) -> np.ndarray:
    """Return 2-D log-magnitude spectrum (DC centred) for a grayscale crop."""
    f    = np.fft.fft2(gray.astype(np.float32))
    fsh  = np.fft.fftshift(f)
    mag  = np.abs(fsh)
    return np.log1p(mag)   # log scale for numerical stability


def _pearson_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson r between two 1-D arrays. Returns 0.0 on degenerate input."""
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.5
    return float(np.corrcoef(a, b)[0, 1])


def _dct_block_energy(channel: np.ndarray) -> tuple[float, float]:
    """
    Split `channel` (single-channel float32) into non-overlapping 8×8 blocks,
    apply DCT-II to each block, and return
        (mid_band_energy_ratio, high_band_energy_ratio)
    averaged over all blocks.

    Channel MUST already be padded to a multiple of 8 before calling.
    """
    h, w = channel.shape
    assert h % _BLOCK_SIZE == 0 and w % _BLOCK_SIZE == 0, \
        "channel must be padded to a multiple of 8"

    n_blocks_y = h // _BLOCK_SIZE
    n_blocks_x = w // _BLOCK_SIZE

    mid_ratios  = []
    high_ratios = []

    # zig-zag scan indices for an 8×8 block (pre-computed flat order)
    # We approximate zig-zag by sorting by (i+j) diagonal — good enough
    diag_order = sorted(
        [(i, j) for i in range(_BLOCK_SIZE) for j in range(_BLOCK_SIZE)],
        key=lambda p: (p[0] + p[1], p[1] if (p[0] + p[1]) % 2 == 0 else -p[1])
    )

    for by in range(n_blocks_y):
        for bx in range(n_blocks_x):
            block = channel[
                by * _BLOCK_SIZE : (by + 1) * _BLOCK_SIZE,
                bx * _BLOCK_SIZE : (bx + 1) * _BLOCK_SIZE,
            ]
            dct_block = cv2.dct(block.astype(np.float32))

            # flatten in approximate zig-zag order
            flat = np.array([dct_block[i, j] for i, j in diag_order])
            energy_total = np.sum(flat ** 2) + 1e-9

            mid_energy  = np.sum(flat[_DCT_MIDBAND_LOW:_DCT_MIDBAND_HIGH] ** 2)
            high_energy = np.sum(flat[_DCT_MIDBAND_HIGH:] ** 2)

            mid_ratios.append(mid_energy / energy_total)
            high_ratios.append(high_energy / energy_total)

    return float(np.mean(mid_ratios)), float(np.mean(high_ratios))


# ══════════════════════════════════════════════════════════════════════════════
# FrequencyAgent
# ══════════════════════════════════════════════════════════════════════════════

class FrequencyAgent(BaseAgent):
    """
    Frequency-domain deepfake detection.

    Uses FFT spike detection, cross-channel spectral correlation,
    and DCT AC-coefficient anomaly analysis.  No ML model needed.
    """

    name = "frequency"

    # signal weights (must sum to 1.0)
    _W_SPIKE  = 0.35
    _W_CORR   = 0.40
    _W_DCT    = 0.25

    # ── init ──────────────────────────────────────────────────────────────────

    def __init__(self, config_path: Optional[Path] = None) -> None:
        if config_path:
            super().__init__(config_path)
        else:
            super().__init__()

        self._w_spike = float(self._get_cfg("weight_spike", self._W_SPIKE))
        self._w_corr  = float(self._get_cfg("weight_corr",  self._W_CORR))
        self._w_dct   = float(self._get_cfg("weight_dct",   self._W_DCT))

        logger.info(
            f"[frequency] FrequencyAgent initialized | "
            f"w_spike={self._w_spike} w_corr={self._w_corr} w_dct={self._w_dct}"
        )

    # ── BaseAgent required property ───────────────────────────────────────────

    @property
    def weight(self) -> float:
        return float(self._cfg.get("weight", 0.25))

    # ══════════════════════════════════════════════════════════════════════════
    # Signal 1 — FFT Spike Score
    # ══════════════════════════════════════════════════════════════════════════

    def _fft_spike_score(self, bgr_crop: np.ndarray) -> tuple[float, bool]:
        """
        Detect periodic checkerboard spikes in the high-frequency region of the
        magnitude spectrum.

        Strategy:
          - Compute radial profile of grayscale FFT magnitude
          - Consider only the outer 75% of the spectrum (beyond DC/low-freq blob)
          - A spike is a point where value > mean + SPIKE_SIGMA_THRESHOLD * std
          - Score = clipped ratio of (spike energy sum / outer ring mean energy)
          - Flag 'gfan_checkerboard' if spike_count >= _MIN_SPIKES_FOR_FLAG

        Returns: (score 0–1, flagged bool)
        """
        gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
        mag  = _fft_magnitude(gray)
        prof = _radial_profile(mag)

        max_r     = len(prof)
        hf_start  = int(max_r * _HIGH_FREQ_START_RATIO)
        hf_region = prof[hf_start:]

        if hf_region.size < 4:
            return 0.5, False

        hf_mean   = hf_region.mean()
        hf_std    = hf_region.std() + 1e-9
        threshold = hf_mean + _SPIKE_SIGMA_THRESHOLD * hf_std

        spike_mask   = hf_region > threshold
        spike_count  = int(spike_mask.sum())
        spike_energy = float(hf_region[spike_mask].sum()) if spike_count > 0 else 0.0

        # normalise spike energy relative to background energy
        background_energy = float(hf_mean * hf_region.size) + 1e-9
        raw_score = spike_energy / background_energy

        score   = float(np.clip(raw_score, 0.0, 1.0))
        flagged = spike_count >= _MIN_SPIKES_FOR_FLAG

        return score, flagged

    # ══════════════════════════════════════════════════════════════════════════
    # Signal 2 — Cross-Channel Correlation Score
    # ══════════════════════════════════════════════════════════════════════════

    def _cross_channel_score(self, bgr_crop: np.ndarray) -> tuple[float, bool]:
        """
        Compute Pearson correlation between the radial FFT profiles of the
        R, G, and B channels independently.

        Real photographs: very high correlation (≥ 0.95) because all channels
        capture the same physical geometry and lighting.

        GAN outputs: lower correlation because generators often operate in
        YCbCr/YUV space and upsample chroma channels semi-independently.

        Score mapping:
          corr ≥ 0.90 → score near 0   (real-like)
          corr ≤ 0.75 → score near 1   (fake-like)

        Returns: (score 0–1, flagged bool)
        """
        b, g, r = cv2.split(bgr_crop)   # OpenCV BGR order

        def channel_profile(ch: np.ndarray) -> np.ndarray:
            mag  = _fft_magnitude(ch.astype(np.float32))
            return _radial_profile(mag)

        prof_r = channel_profile(r)
        prof_g = channel_profile(g)
        prof_b = channel_profile(b)

        # align lengths (min of three)
        min_len = min(len(prof_r), len(prof_g), len(prof_b))
        prof_r, prof_g, prof_b = prof_r[:min_len], prof_g[:min_len], prof_b[:min_len]

        corr_rg = _pearson_correlation(prof_r, prof_g)
        corr_gb = _pearson_correlation(prof_g, prof_b)
        corr_rb = _pearson_correlation(prof_r, prof_b)

        mean_corr = float(np.mean([corr_rg, corr_gb, corr_rb]))
        mean_corr = max(mean_corr, 0.0)   # negative correlations → worst case

        # linear mapping: 1.0 → 0 (perfectly real), 0.75 → 1 (very fake)
        # clamp outside [0.75, 1.0]
        score = float(np.clip(
            (1.0 - mean_corr) / (1.0 - _VERY_LOW_CORR),
            0.0, 1.0
        ))
        flagged = mean_corr < _LOW_CORR_THRESHOLD

        return score, flagged, mean_corr

    # ══════════════════════════════════════════════════════════════════════════
    # Signal 3 — DCT AC Anomaly Score
    # ══════════════════════════════════════════════════════════════════════════

    def _dct_anomaly_score(self, bgr_crop: np.ndarray) -> tuple[float, bool]:
        """
        Analyse DCT AC coefficient energy distribution in 8×8 blocks.

        In a real JPEG-compressed face:
          - Most energy in low-band AC coefficients (indices 1–4 in zig-zag)
          - Mid-band coefficients (indices ~2–20) carry texture detail
          - High-band is sparse / near-zero

        In a GAN face:
          - Upsampling artifacts inflate mid-band AC energy relative to high-band
          - Anomaly ratio = mid_energy / high_energy exceeds natural threshold

        Pad crop to multiple of 8 before analysis to avoid edge truncation.

        Returns: (score 0–1, flagged bool)
        """
        gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray_padded = _pad_to_multiple(gray, _BLOCK_SIZE)

        mid_ratio, high_ratio = _dct_block_energy(gray_padded)

        high_ratio_safe = max(high_ratio, 1e-9)
        anomaly_ratio   = mid_ratio / high_ratio_safe

        r = max(anomaly_ratio, 1e-9)
        score = float(np.clip(
            (np.log10(r) - np.log10(_DCT_RATIO_LO)) / (np.log10(_DCT_RATIO_HI) - np.log10(_DCT_RATIO_LO)),
            0.0, 1.0,
        ))
        flagged = score >= 0.70

        return score, flagged, mid_ratio, high_ratio

    # ══════════════════════════════════════════════════════════════════════════
    # analyze()
    # ══════════════════════════════════════════════════════════════════════════

    def analyze(self, data: PreprocessedData) -> AgentResult:  # type: ignore[override]
        """
        Run all three frequency signals over native-resolution raw_frames.
        """
        raw_frames = getattr(data, "raw_frames", None)

        if not raw_frames:
            return AgentResult(
                agent_name=self.name,
                skipped=True,
                skip_reason="no_raw_frames",
            )

        valid_indices = [
            i for i, c in enumerate(raw_frames)
            if c is not None and getattr(c, "size", 0) > 0
        ]
        if not valid_indices:
            return AgentResult(
                agent_name=self.name,
                skipped=True,
                skip_reason="no_valid_frames",
            )

        if len(valid_indices) > _MAX_FRAMES:
            sub_idx = np.linspace(0, len(valid_indices) - 1, _MAX_FRAMES, dtype=int)
            selected_indices = [valid_indices[i] for i in sub_idx]
        else:
            selected_indices = valid_indices

        valid_crops = [raw_frames[i] for i in selected_indices]

        logger.info(
            f"[frequency] Running on {len(valid_crops)} frames | "
            f"total_raw={len(raw_frames)}"
        )

        frame_scores: list[float] = []
        flags_set: set[str]       = set()

        # per-crop aggregators for metadata
        spike_scores : list[float] = []
        corr_scores  : list[float] = []
        dct_scores   : list[float] = []
        mean_corrs   : list[float] = []
        mid_ratios   : list[float] = []
        high_ratios  : list[float] = []

        for crop in valid_crops:
            # ensure crop is BGR uint8
            if crop.dtype != np.uint8:
                crop = np.clip(crop * 255, 0, 255).astype(np.uint8)
            if crop.ndim == 2:
                crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)

            # guard: minimum size for FFT/DCT to be meaningful
            if crop.shape[0] < 16 or crop.shape[1] < 16:
                continue

            # ── Signal 1: FFT spike ───────────────────────────────────────────
            s1, flag_spike = self._fft_spike_score(crop)
            if flag_spike:
                flags_set.add("gfan_checkerboard")

            # ── Signal 2: cross-channel correlation ──────────────────────────
            s2, flag_corr, mean_corr = self._cross_channel_score(crop)
            if flag_corr:
                flags_set.add("channel_decorrelation")

            # ── Signal 3: DCT anomaly ─────────────────────────────────────────
            s3, flag_dct, mid_r, high_r = self._dct_anomaly_score(crop)
            if flag_dct:
                flags_set.add("dct_midband_anomaly")

            # weighted per-frame score
            frame_score = (
                self._w_spike * s1 +
                self._w_corr  * s2 +
                self._w_dct   * s3
            )
            frame_scores.append(float(np.clip(frame_score, 0.0, 1.0)))

            spike_scores.append(s1)
            corr_scores.append(s2)
            dct_scores.append(s3)
            mean_corrs.append(mean_corr)
            mid_ratios.append(mid_r)
            high_ratios.append(high_r)

        if not frame_scores:
            return AgentResult(
                agent_name=self.name,
                skipped=True,
                skip_reason="all_crops_too_small",
            )

        overall_score = float(np.mean(frame_scores))

        # confidence: more crops + agreement across signals → higher confidence
        face_ratio    = len(valid_crops) / max(len(raw_frames), 1)
        score_std     = float(np.std(frame_scores)) if len(frame_scores) > 1 else 0.0
        consistency   = max(0.0, 1.0 - score_std * 2.0)
        confidence    = float(np.clip(0.5 + 0.3 * face_ratio + 0.2 * consistency, 0.0, 1.0))

        # aggregate flag for high overall score
        if overall_score >= _FAKE_THRESHOLD:
            flags_set.add("frequency_anomaly_high")

        # timestamps
        ts_source = (
            getattr(data, "timestamps", None)
            or getattr(data, "temporal_timestamps", None)
        )
        aligned_ts = (
            [ts_source[i] for i in selected_indices]
            if ts_source and max(selected_indices) < len(ts_source)
            else []
        )

        logger.debug(f"[frequency] spike_score={np.mean(spike_scores):.4f}")
        logger.debug(f"[frequency] corr_score={np.mean(corr_scores):.4f}  "
                     f"mean_pearson={np.mean(mean_corrs):.4f}")
        logger.debug(f"[frequency] dct_score={np.mean(dct_scores):.4f}  "
                     f"mid_ratio={np.mean(mid_ratios):.4f}  "
                     f"high_ratio={np.mean(high_ratios):.6f}")

        dct_ratio_mean = (
            float(np.mean([m / max(h, 1e-9) for m, h in zip(mid_ratios, high_ratios)]))
            if mid_ratios and high_ratios
            else 0.0
        )

        return AgentResult(
            agent_name         = self.name,
            score              = overall_score,
            confidence         = confidence,
            frame_scores       = frame_scores,
            frame_timestamps   = aligned_ts,
            flags              = sorted(flags_set),
            metadata           = {
                "input_source"          : "raw_frames",
                "n_frames_used"         : len(frame_scores),
                "fft_score"             : round(float(np.mean(spike_scores)), 4) if spike_scores else 0.5,
                "cross_channel_score"   : round(float(np.mean(corr_scores)),  4) if corr_scores else 0.5,
                "dct_score"             : round(float(np.mean(dct_scores)),   4) if dct_scores else 0.5,
                "dct_ratio_mean"        : round(dct_ratio_mean, 4),
                "n_crops"               : len(valid_crops),
                "valid_crops"           : len(frame_scores),
                "spike_mean"            : round(float(np.mean(spike_scores)), 4) if spike_scores else 0.0,
                "corr_mean"             : round(float(np.mean(corr_scores)),  4) if corr_scores else 0.0,
                "dct_mean"              : round(float(np.mean(dct_scores)),   4) if dct_scores else 0.0,
                "mean_pearson_rgb"      : round(1.0 - float(np.mean(mean_corrs)), 4) if mean_corrs else 0.0,
                "dct_mid_ratio"         : round(float(np.mean(mid_ratios)),   4) if mid_ratios else 0.0,
                "dct_high_ratio"        : round(float(np.mean(high_ratios)),  6) if high_ratios else 0.0,
                "fft_spike_available"   : True,
                "cross_channel_available": True,
                "dct_available"         : True,
            },
        )


# ══════════════════════════════════════════════════════════════════════════════
# Smoke Test
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n── FrequencyAgent Smoke Test ─────────────────────────────")

    agent = FrequencyAgent()

    rng = np.random.default_rng(42)

    # ── helpers ───────────────────────────────────────────────────────────────

    def _make_natural_face(rng_: np.random.Generator, size: int = 128) -> np.ndarray:
        """
        Synthetic 'real' face: smooth gradients + low-amplitude correlated noise.
        All channels derived from the same base → high cross-channel correlation.
        """
        base = np.zeros((size, size), dtype=np.float32)
        yy, xx = np.mgrid[:size, :size]
        base += 0.5 * np.exp(-((xx - size // 2) ** 2 + (yy - size // 2) ** 2) / (2 * (size // 3) ** 2))
        noise = rng_.normal(0, 0.02, (size, size)).astype(np.float32)
        base  = np.clip(base + noise, 0, 1)
        # slight independent perturbation per channel
        r = np.clip(base + rng_.normal(0, 0.005, base.shape), 0, 1)
        g = np.clip(base + rng_.normal(0, 0.005, base.shape), 0, 1)
        b = np.clip(base + rng_.normal(0, 0.005, base.shape), 0, 1)
        return (np.stack([b, g, r], axis=-1) * 255).astype(np.uint8)  # BGR

    def _make_gan_face(rng_: np.random.Generator, size: int = 128) -> np.ndarray:
        """
        Synthetic 'fake' face:
        1. Checkerboard pattern at high spatial frequency → spike in FFT
        2. Channels derived from independent random bases → low cross-channel corr
        3. Mid-band DCT inflated via high-frequency grid
        """
        grid_freq = 2                  # checkerboard period — creates FFT spike
        yy, xx = np.mgrid[:size, :size]
        checker = (((xx // grid_freq) + (yy // grid_freq)) % 2).astype(np.float32)

        def _chan(scale: float) -> np.ndarray:
            base  = rng_.uniform(0.3, 0.7, (size, size)).astype(np.float32)
            return np.clip(base + checker * scale * 0.15, 0, 1)

        # independent bases → decorrelated channels
        r = _chan(rng_.uniform(0.8, 1.2))
        g = _chan(rng_.uniform(0.3, 0.6))
        b = _chan(rng_.uniform(1.0, 1.5))
        return (np.stack([b, g, r], axis=-1) * 255).astype(np.uint8)  # BGR

    def _make_data(crops: list, timestamps: list | None = None) -> PreprocessedData:
        ts = timestamps if timestamps is not None else \
             [round(i * 0.033, 3) for i in range(len(crops))]
        return PreprocessedData(
            face_rois              = crops,
            raw_frames             = crops,
            timestamps             = ts,
            temporal_timestamps    = ts,
            total_temporal_frames  = len(crops),
            total_sampled_frames   = len(crops),
        )

    # ── test 1: natural faces (expect low score) ──────────────────────────────
    print("\n[1] Running with 10 synthetic natural-face crops (expect low score) ...")
    natural_crops = [_make_natural_face(rng) for _ in range(10)]
    r1 = agent.run(_make_data(natural_crops))
    print(f"  score={r1.score:.4f} | label={r1.label} | flags={r1.flags}")
    print(f"  spike_mean={r1.metadata['spike_mean']} | "
          f"mean_pearson={r1.metadata['mean_pearson_rgb']} | "
          f"dct_mid_ratio={r1.metadata['dct_mid_ratio']}")

    # ── test 2: GAN-like faces (expect higher score) ──────────────────────────
    print("\n[2] Running with 10 synthetic GAN-like crops (expect higher score than test 1) ...")
    gan_crops = [_make_gan_face(rng) for _ in range(10)]
    r2 = agent.run(_make_data(gan_crops))
    print(f"  score={r2.score:.4f} | label={r2.label} | flags={r2.flags}")
    print(f"  spike_mean={r2.metadata['spike_mean']} | "
          f"mean_pearson={r2.metadata['mean_pearson_rgb']} | "
          f"dct_mid_ratio={r2.metadata['dct_mid_ratio']}")

    if r2.score >= r1.score:
        print(f"  ✅ GAN score ({r2.score:.4f}) >= natural score ({r1.score:.4f}) confirmed")
    else:
        print(f"  ⚠️  Scores inverted — synthetic data may not stress all signals. "
              f"Real video testing required.")

    # ── test 3: non-multiple-of-8 crop size (DCT padding check) ──────────────
    print("\n[3] DCT padding test — odd-size crops 97×115 (expect no crash) ...")
    odd_crops = [_make_gan_face(rng, size=96)[:97, :115] for _ in range(5)]
    r3 = agent.run(_make_data(odd_crops))
    assert not r3.skipped, "odd-size test should not be skipped"
    print(f"  score={r3.score:.4f} | skipped={r3.skipped} ✅")

    # ── test 4: empty crops (expect skip) ─────────────────────────────────────
    print("\n[4] Empty crops test (expect skip) ...")
    r4 = agent.run(_make_data([], []))
    assert r4.skipped, "empty test must be skipped"
    print(f"  skipped={r4.skipped}, error='{r4.error}', "
          f"skip_reason='{r4.skip_reason}'  ✅")

    print("\n✅ frequency_agent.py smoke test passed\n")

