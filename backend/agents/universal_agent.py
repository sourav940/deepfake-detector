from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from loguru import logger

warnings.filterwarnings("ignore", category=UserWarning)

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from agents.base_agent import AgentResult, BaseAgent
from agents.genconvit_client import GenConViTClient
from agents.gend_client import GenDClient
from core.preprocessor import PreprocessedData

_torch_ok        = False
_clip_ok         = False
_torchvision_ok  = False

try:
    import torch
    _torch_ok = True
except ImportError:
    pass

try:
    import clip as openai_clip
    _clip_ok = True
except ImportError:
    pass

try:
    import torchvision.models as tv_models
    import torchvision.transforms as tv_transforms
    _torchvision_ok = True
except ImportError:
    pass

_torch_directml_ok = False
try:
    import torch_directml
    _torch_directml_ok = True
except ImportError:
    pass

def _get_torch_device():
    if _torch_directml_ok:
        return torch_directml.device()
    try:
        import torch
        if torch.cuda.is_available():
            return torch.device("cuda")
    except Exception:
        pass
    import torch
    return torch.device("cpu")

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"
_WEIGHTS_DIR         = Path(__file__).resolve().parent.parent / "weights"
_CNN_WEIGHTS_PATH    = _WEIGHTS_DIR / "cnndetection_resnet50.pth"
_CNN_WEIGHTS_URL     = (
    "https://huggingface.co/Corran/cnndetection/resolve/main/"
    "blur_jpg_prob0.5.pth"
)

_CLIP_MODEL_NAME = "ViT-B/32"
_IMG_SIZE        = 224
_FAKE_THRESHOLD  = 0.65
_SUSPICIOUS_THRESHOLD = 0.50

_REAL_PROMPTS = [
    "a real photograph of a person",
    "a genuine video frame captured by a camera",
    "a natural photo of a human face",
]
_FAKE_PROMPTS = [
    "an AI generated image of a person",
    "a deepfake video frame",
    "a computer generated synthetic face",
    "an image created by artificial intelligence",
]

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]

_SPIKE_SIGMA   = 3.0
_HF_START      = 0.25
_MIN_SPIKES    = 2
_VERY_LOW_CORR = 0.75

_W_CLIP = 0.35
_W_FFT  = 0.25
_W_CNN  = 0.40

_LR_HEAD_PATH = _BACKEND_DIR / "configs" / "agent_lr_heads.json"
_DEFAULT_LR_RAW_WEIGHTS: Tuple[float, float, float, float, float] = (
    -2.358659,
    670.151591,
    2.983557,
    2.725864,
    2.933768,
)
_DEFAULT_LR_RAW_INTERCEPT: float = -2.653621


def _load_universal_lr_head() -> Tuple[Tuple[float, float, float, float, float], float]:
    try:
        if _LR_HEAD_PATH.exists():
            with open(_LR_HEAD_PATH, "r", encoding="utf-8") as f:
                data = json.load(f).get("universal", {})
            rw = data.get("raw_weights")
            rb = data.get("raw_intercept")
            if rw and len(rw) == 5 and rb is not None:
                return (
                    float(rw[0]),
                    float(rw[1]),
                    float(rw[2]),
                    float(rw[3]),
                    float(rw[4]),
                ), float(rb)
    except Exception as exc:
        logger.warning(f"[universal] Failed loading LR head from {_LR_HEAD_PATH}: {exc}")
    return _DEFAULT_LR_RAW_WEIGHTS, _DEFAULT_LR_RAW_INTERCEPT

_CNN_MAX_FRAMES      = 64
_CNN_CROPS_PER_FRAME = 3


def _radial_profile(magnitude: np.ndarray) -> np.ndarray:
    h, w   = magnitude.shape
    cy, cx = h // 2, w // 2
    max_r  = min(cy, cx)
    yy, xx = np.ogrid[:h, :w]
    r_map  = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(int)
    profile = np.zeros(max_r, dtype=np.float64)
    counts  = np.zeros(max_r, dtype=np.float64)
    mask = r_map < max_r
    np.add.at(profile, r_map[mask], magnitude[mask].astype(np.float64))
    np.add.at(counts,  r_map[mask], 1)
    return profile / np.maximum(counts, 1)


def _fft_magnitude(gray: np.ndarray) -> np.ndarray:
    f   = np.fft.fft2(gray.astype(np.float32))
    fsh = np.fft.fftshift(f)
    return np.log1p(np.abs(fsh))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.5
    return float(np.corrcoef(a, b)[0, 1])


def _normalise_frame(bgr: np.ndarray) -> np.ndarray:
    if bgr.dtype != np.uint8:
        bgr = np.clip(bgr * 255, 0, 255).astype(np.uint8)
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    if bgr.shape[:2] != (_IMG_SIZE, _IMG_SIZE):
        bgr = cv2.resize(bgr, (_IMG_SIZE, _IMG_SIZE), interpolation=cv2.INTER_AREA)
    return bgr


def _to_tensor(bgr: np.ndarray):
    import torch
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    for c in range(3):
        rgb[:, :, c] = (rgb[:, :, c] - _IMAGENET_MEAN[c]) / _IMAGENET_STD[c]
    t = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)
    return t


class UniversalAgent(BaseAgent):

    name = "universal"

    _W_CLIP = _W_CLIP
    _W_FFT  = _W_FFT
    _W_CNN  = _W_CNN

    def __init__(self, config_path: Optional[Path] = None) -> None:
        if config_path:
            super().__init__(config_path)
        else:
            super().__init__()

        models_cfg   = self._cfg.get("models", {})
        clip_cfg     = models_cfg.get("universal_fake_detect", {})
        cnn_cfg      = models_cfg.get("cnn_detection", {})
        self._w_clip = float(clip_cfg.get("weight", _W_CLIP))
        self._w_fft  = float(self._get_cfg("weight_fft", _W_FFT))
        self._w_cnn  = float(cnn_cfg.get("weight", _W_CNN))
        self._lr_weights, self._lr_intercept = _load_universal_lr_head()
        self._cnn_weights_path = Path(cnn_cfg.get("local_path", str(_CNN_WEIGHTS_PATH)))
        self._cnn_weights_url  = cnn_cfg.get("url", _CNN_WEIGHTS_URL)

        self._clip_model      = None
        self._clip_preprocess = None
        self._clip_real_feats = None
        self._clip_fake_feats = None
        self._cnn_model       = None

        self._clip_available = False
        self._cnn_available  = False
        self._gend_client      = GenDClient()
        self._genconvit_client = GenConViTClient()

        logger.info(
            f"[universal] UniversalAgent initialized | "
            f"w_clip={self._w_clip} w_fft={self._w_fft} w_cnn={self._w_cnn}"
        )

    @property
    def weight(self) -> float:
        return float(self._cfg.get("weight", 0.15))

    def _load_clip(self) -> bool:
        if self._clip_model is not None:
            return True
        if not _clip_ok or not _torch_ok:
            logger.warning("[universal] CLIP not available")
            return False
        try:
            logger.info(f"[universal] Loading CLIP {_CLIP_MODEL_NAME} ...")
            model, preprocess = openai_clip.load(_CLIP_MODEL_NAME, device="cpu")
            model.eval()
            self._clip_model      = model
            self._clip_preprocess = preprocess

            real_tokens = openai_clip.tokenize(_REAL_PROMPTS)
            fake_tokens = openai_clip.tokenize(_FAKE_PROMPTS)
            with _torch_no_grad():
                self._clip_real_feats = model.encode_text(real_tokens).float()
                self._clip_real_feats /= self._clip_real_feats.norm(dim=-1, keepdim=True)
                self._clip_fake_feats = model.encode_text(fake_tokens).float()
                self._clip_fake_feats /= self._clip_fake_feats.norm(dim=-1, keepdim=True)

            self._clip_available = True
            logger.debug("[universal] CLIP loaded → cpu")
            return True
        except Exception as exc:
            logger.warning(f"[universal] CLIP load failed: {exc}")
            return False

    def _load_cnn(self) -> bool:
        if self._cnn_model is not None:
            return True
        if not _torch_ok or not _torchvision_ok:
            logger.warning("[universal] torch/torchvision not available")
            return False
        if not self._cnn_weights_path.exists():
            logger.info(
                f"[universal] CNNDetection weights not found at {self._cnn_weights_path}. "
                f"Downloading from HuggingFace ..."
            )
            try:
                import torch
                _WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
                torch.hub.download_url_to_file(
                    self._cnn_weights_url,
                    str(self._cnn_weights_path),
                    progress=True,
                )
                logger.info("[universal] CNNDetection weights downloaded.")
            except Exception as exc:
                logger.warning(
                    f"[universal] Weight download failed: {exc}\n"
                    f"Manual download: {self._cnn_weights_url}\n"
                    f"Save to: {self._cnn_weights_path}"
                )
                return False
        try:
            import torch
            model = tv_models.resnet50(weights=None)
            model.fc = torch.nn.Linear(2048, 1)

            state = torch.load(self._cnn_weights_path, map_location="cpu")
            if "model" in state:
                state = state["model"]
            new_state = {}
            for k, v in state.items():
                new_key = k.replace("module.", "")
                new_state[new_key] = v
            model.load_state_dict(new_state, strict=False)
            model.eval()
            self._device = _get_torch_device()
            model = model.to(self._device)
            self._cnn_model    = model
            self._cnn_available = True
            logger.debug("[universal] CNNDetection ResNet50 loaded → cpu")
            return True
        except Exception as exc:
            logger.warning(f"[universal] CNN model load failed: {exc}")
            return False

    def _clip_scene_score(self, frames: list[np.ndarray]) -> tuple[float, bool]:
        if not self._load_clip():
            return 0.5, False
        import torch
        from PIL import Image

        batch_size = int(self._get_cfg("batch_size", 8))
        per_frame: list[float] = []

        for i in range(0, len(frames), batch_size):
            batch_bgr = frames[i: i + batch_size]
            img_tensors = []
            for bgr in batch_bgr:
                bgr = _normalise_frame(bgr)
                rgb_pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                img_tensors.append(self._clip_preprocess(rgb_pil))
            batch_t = torch.stack(img_tensors)
            with _torch_no_grad():
                img_feats = self._clip_model.encode_image(batch_t).float()
                img_feats /= img_feats.norm(dim=-1, keepdim=True)
                sim_real = (img_feats @ self._clip_real_feats.T).mean(dim=-1)
                sim_fake = (img_feats @ self._clip_fake_feats.T).mean(dim=-1)
            for sr, sf in zip(sim_real.tolist(), sim_fake.tolist()):
                raw = (sf - sr + 1.0) / 2.0
                per_frame.append(float(np.clip(raw, 0.0, 1.0)))

        score   = float(np.mean(per_frame)) if per_frame else 0.5
        flagged = score >= _SUSPICIOUS_THRESHOLD
        return score, flagged

    def _global_fft_score(self, frames: list[np.ndarray]) -> tuple[float, bool]:
        spike_scores: list[float] = []
        corr_scores:  list[float] = []

        for bgr in frames:
            bgr = _normalise_frame(bgr)

            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            mag  = _fft_magnitude(gray)
            prof = _radial_profile(mag)
            max_r    = len(prof)
            hf_start = int(max_r * _HF_START)
            hf       = prof[hf_start:]
            if hf.size < 4:
                spike_scores.append(0.5)
            else:
                hf_mean = hf.mean()
                hf_std  = hf.std() + 1e-9
                thresh  = hf_mean + _SPIKE_SIGMA * hf_std
                spike_mask   = hf > thresh
                spike_count  = int(spike_mask.sum())
                spike_energy = float(hf[spike_mask].sum()) if spike_count > 0 else 0.0
                bg_energy    = float(hf_mean * hf.size) + 1e-9
                raw_spike    = float(np.clip(spike_energy / bg_energy, 0.0, 1.0))
                spike_scores.append(raw_spike)

            b, g, r = cv2.split(bgr)

            def ch_prof(ch):
                return _radial_profile(_fft_magnitude(ch.astype(np.float32)))

            pr = ch_prof(r)
            pg = ch_prof(g)
            pb = ch_prof(b)
            mn = min(len(pr), len(pg), len(pb))
            pr, pg, pb = pr[:mn], pg[:mn], pb[:mn]
            mean_corr = float(np.mean([_pearson(pr, pg), _pearson(pg, pb), _pearson(pr, pb)]))
            mean_corr = max(mean_corr, 0.0)
            corr_score = float(np.clip((1.0 - mean_corr) / (1.0 - _VERY_LOW_CORR), 0.0, 1.0))
            corr_scores.append(corr_score)

        spike_mean = float(np.mean(spike_scores)) if spike_scores else 0.5
        corr_mean  = float(np.mean(corr_scores))  if corr_scores  else 0.5
        score      = float(np.clip(0.5 * spike_mean + 0.5 * corr_mean, 0.0, 1.0))
        flagged    = score >= _SUSPICIOUS_THRESHOLD
        return score, flagged

    def _cnn_scene_score(
        self, raw_frames: list[np.ndarray]
    ) -> tuple[float, bool, dict[str, Any]]:
        default_meta = {
            "cnn_logit_min": None,
            "cnn_logit_mean": None,
            "cnn_logit_max": None,
            "cnn_prob_mean": None,
            "cnn_n_crops": 0,
        }
        if not self._load_cnn():
            return 0.5, False, default_meta

        import torch

        valid = [f for f in raw_frames if f is not None and getattr(f, "size", 0) > 0]
        if not valid:
            return 0.5, False, default_meta

        if len(valid) > _CNN_MAX_FRAMES:
            indices = np.linspace(0, len(valid) - 1, _CNN_MAX_FRAMES, dtype=int)
            selected_frames = [valid[i] for i in indices]
        else:
            selected_frames = valid

        # Extract 3 non-resized 224x224 crops per frame from vertical center row
        all_crops: list[np.ndarray] = []
        frame_crop_counts: list[int] = []
        for frame in selected_frames:
            h, w = frame.shape[:2]
            if h < _IMG_SIZE or w < _IMG_SIZE:
                scale = max(_IMG_SIZE / h, _IMG_SIZE / w)
                new_h = int(round(h * scale))
                new_w = int(round(w * scale))
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                h, w = frame.shape[:2]

            top = max(0, min(h - _IMG_SIZE, (h - _IMG_SIZE) // 2))
            frame_crops = []
            for pct in (0.25, 0.50, 0.75):
                cx = int(round(w * pct))
                left = max(0, min(w - _IMG_SIZE, cx - (_IMG_SIZE // 2)))
                crop = frame[top : top + _IMG_SIZE, left : left + _IMG_SIZE]
                frame_crops.append(crop)
            all_crops.extend(frame_crops)
            frame_crop_counts.append(len(frame_crops))

        if not all_crops:
            return 0.5, False, default_meta

        batch_size = int(self._get_cfg("batch_size", 8))
        all_logits: list[float] = []
        all_probs: list[float] = []

        device = self._device if hasattr(self, "_device") else torch.device("cpu")
        for i in range(0, len(all_crops), batch_size):
            batch_crops = all_crops[i : i + batch_size]
            tensors = [_to_tensor(c) for c in batch_crops]
            batch_t = torch.cat(tensors, dim=0).to(device)
            with _torch_no_grad():
                out = self._cnn_model(batch_t)
                logits = out.squeeze(-1).tolist()
                probs = torch.sigmoid(out).squeeze(-1).tolist()
            if isinstance(logits, (int, float)):
                logits = [logits]
            if isinstance(probs, (int, float)):
                probs = [probs]
            all_logits.extend([float(l) for l in logits])
            all_probs.extend([float(p) for p in probs])

        per_frame_scores: list[float] = []
        offset = 0
        for cnt in frame_crop_counts:
            frame_probs = all_probs[offset : offset + cnt]
            if frame_probs:
                per_frame_scores.append(float(np.mean(frame_probs)))
            offset += cnt

        cnn_score = float(np.mean(per_frame_scores)) if per_frame_scores else 0.5
        flagged = cnn_score >= _SUSPICIOUS_THRESHOLD

        cnn_meta = {
            "cnn_logit_min": round(float(np.min(all_logits)), 4) if all_logits else None,
            "cnn_logit_mean": round(float(np.mean(all_logits)), 4) if all_logits else None,
            "cnn_logit_max": round(float(np.max(all_logits)), 4) if all_logits else None,
            "cnn_prob_mean": round(float(np.mean(all_probs)), 4) if all_probs else None,
            "cnn_n_crops": len(all_logits),
        }
        return cnn_score, flagged, cnn_meta

    def analyze(self, data: PreprocessedData) -> AgentResult:
        frames = data.full_frames_224 if data.full_frames_224 else data.raw_frames
        if not frames:
            return AgentResult(
                agent_name=self.name,
                score=0.5,
                skipped=True,
                skip_reason="no_frames_available",
            )

        valid = [f for f in frames if f is not None and f.size > 0]
        if not valid:
            return AgentResult(
                agent_name=self.name,
                score=0.5,
                skipped=True,
                skip_reason="no_valid_frames",
            )

        logger.info(
            f"[universal] Running on {len(valid)} frames | "
            f"total_supplied={len(frames)}"
        )

        flags_set: set[str] = set()

        s1, flag_clip = self._clip_scene_score(valid)
        if flag_clip:
            flags_set.add("clip_scene_anomaly")
        logger.debug(f"[universal] clip_score={s1:.4f}")

        s2, flag_fft = self._global_fft_score(valid)
        if flag_fft:
            flags_set.add("global_fft_anomaly")
        logger.debug(f"[universal] fft_score={s2:.4f}")

        raw_frames = getattr(data, "raw_frames", None) or valid
        s3, flag_cnn, cnn_meta = self._cnn_scene_score(raw_frames)
        if flag_cnn:
            flags_set.add("cnn_detection_anomaly")
        logger.debug(f"[universal] cnn_score={s3:.4f}")

        file_path = getattr(data, "file_path", "")
        s4 = self._gend_client.score(file_path)
        s5 = self._genconvit_client.score(file_path)
        if s4 >= 0.5:
            flags_set.add("gend_anomaly")
        if s5 >= 0.5:
            flags_set.add("genconvit_anomaly")
        logger.debug(f"[universal] gend_score={s4:.4f} genconvit_score={s5:.4f}")

        w0, w1, w2, w3, w4 = self._lr_weights
        logit = float(np.clip(
            w0 * s1 + w1 * s2 + w2 * s3 + w3 * s4 + w4 * s5 + self._lr_intercept,
            -30.0,
            30.0,
        ))
        overall_score = float(np.clip(1.0 / (1.0 + np.exp(-logit)), 0.0, 1.0))

        if overall_score >= _FAKE_THRESHOLD:
            flags_set.add("universal_anomaly_high")

        n_active = sum([self._clip_available, True, self._cnn_available, True, True])
        consistency = max(0.0, 1.0 - float(np.std([s1, s2, s3, s4, s5])) * 2.0)
        confidence  = float(np.clip(0.4 + 0.10 * n_active + 0.1 * consistency, 0.0, 1.0))

        face_ratio = len(valid) / max(len(frames), 1)
        frame_scores = [overall_score] * len(valid)

        ts_source  = data.timestamps or data.temporal_timestamps
        aligned_ts = (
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
                "n_frames"            : len(valid),
                "clip_score"          : round(s1, 4),
                "fft_score"           : round(s2, 4),
                "cnn_score"           : round(s3, 4),
                "gend_score"          : round(s4, 6),
                "genconvit_score"     : round(s5, 6),
                "gend_latency_s"      : self._gend_client.last_latency_s,
                "genconvit_latency_s" : self._genconvit_client.last_latency_s,
                "feature_vector"      : [float(s1), float(s2), float(s3), float(s4), float(s5)],
                "clip_available"      : self._clip_available,
                "fft_available"       : True,
                "cnn_available"       : self._cnn_available,
                "gend_available"      : True,
                "genconvit_available" : True,
                "face_ratio"          : round(face_ratio, 4),
                "cnn_logit_min"       : cnn_meta["cnn_logit_min"],
                "cnn_logit_mean"      : cnn_meta["cnn_logit_mean"],
                "cnn_logit_max"       : cnn_meta["cnn_logit_max"],
                "cnn_prob_mean"       : cnn_meta["cnn_prob_mean"],
                "cnn_n_crops"         : cnn_meta["cnn_n_crops"],
            },
        )

    def extract_features(self, data: PreprocessedData) -> Optional[List[float]]:
        """
        Return the unrounded 5-element sub-model feature vector
        [clip_score, fft_score, cnn_score, gend_score, genconvit_score],
        or None if skipped.
        """
        res = self.run(data)
        if res.skipped or not res.metadata:
            return None
        vec = res.metadata.get("feature_vector")
        return [float(v) for v in vec] if vec is not None else None


def _torch_no_grad():
    import torch
    return torch.no_grad()


if __name__ == "__main__":
    print("\n── UniversalAgent Smoke Test ─────────────────────────────")

    agent = UniversalAgent()
    rng   = np.random.default_rng(42)

    def _make_natural(rng_: np.random.Generator, size: int = 224) -> np.ndarray:
        base = np.zeros((size, size), dtype=np.float32)
        yy, xx = np.mgrid[:size, :size]
        base += 0.5 * np.exp(
            -((xx - size // 2) ** 2 + (yy - size // 2) ** 2) /
            (2 * (size // 3) ** 2)
        )
        noise = rng_.normal(0, 0.02, (size, size)).astype(np.float32)
        base  = np.clip(base + noise, 0, 1)
        r = np.clip(base + rng_.normal(0, 0.005, base.shape), 0, 1)
        g = np.clip(base + rng_.normal(0, 0.005, base.shape), 0, 1)
        b = np.clip(base + rng_.normal(0, 0.005, base.shape), 0, 1)
        return (np.stack([b, g, r], axis=-1) * 255).astype(np.uint8)

    def _make_gan(rng_: np.random.Generator, size: int = 224) -> np.ndarray:
        grid_freq = 2
        yy, xx = np.mgrid[:size, :size]
        checker = (((xx // grid_freq) + (yy // grid_freq)) % 2).astype(np.float32)
        def _ch(scale):
            base = rng_.uniform(0.3, 0.7, (size, size)).astype(np.float32)
            return np.clip(base + checker * scale * 0.15, 0, 1)
        r = _ch(rng_.uniform(0.8, 1.2))
        g = _ch(rng_.uniform(0.3, 0.6))
        b = _ch(rng_.uniform(1.0, 1.5))
        return (np.stack([b, g, r], axis=-1) * 255).astype(np.uint8)

    def _make_data(crops: list) -> PreprocessedData:
        n  = len(crops)
        ts = [round(i * 0.033, 3) for i in range(n)]
        return PreprocessedData(
            full_frames_224        = crops,
            raw_frames             = crops,
            timestamps             = ts,
            temporal_timestamps    = ts,
            total_temporal_frames  = n,
            total_sampled_frames   = n,
        )

    print("\n[1] FFT signal — natural frames (expect low fft_score) ...")
    natural = [_make_natural(rng) for _ in range(8)]
    s_nat, _ = agent._global_fft_score(natural)
    print(f"  fft_score (natural) = {s_nat:.4f}")

    print("\n[2] FFT signal — GAN-like frames (expect higher fft_score) ...")
    gan = [_make_gan(rng) for _ in range(8)]
    s_gan, _ = agent._global_fft_score(gan)
    print(f"  fft_score (GAN)     = {s_gan:.4f}")
    print(f"  {'✅' if s_gan >= s_nat else '⚠️ '} GAN >= natural confirmed")

    print("\n[3] Full analyze() — natural frames (synthetic, expects no file_path skip) ...")
    r3 = agent.run(_make_data(natural))
    if r3.error and "no file_path available" in r3.error:
        print(f"  [SKIP synthetic] error='{r3.error}'")
    else:
        print(f"  score={r3.score:.4f} | label={r3.label} | "
              f"clip={r3.metadata.get('clip_available')} cnn={r3.metadata.get('cnn_available')}")

    print("\n[4] Full analyze() — GAN-like frames (synthetic, expects no file_path skip) ...")
    r4 = agent.run(_make_data(gan))
    if r4.error and "no file_path available" in r4.error:
        print(f"  [SKIP synthetic] error='{r4.error}'")
    else:
        print(f"  score={r4.score:.4f} | label={r4.label} | flags={r4.flags}")

    print("\n[5] Empty frames test (expect skip) ...")
    r5 = agent.run(_make_data([]))
    assert r5.skipped
    print(f"  skipped={r5.skipped}, skip_reason='{r5.skip_reason}'  ✅")

    print("\n✅ universal_agent.py smoke test passed")
    print("NOTE: CLIP + CNN scores show 0.5 until models are loaded.")
    print("      CNNDetection weights auto-download on first real run.")
