from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import numpy as np
from loguru import logger

from agents.base_agent import BaseAgent, AgentResult
from core.preprocessor import PreprocessedData
try:
    import torch
    import torchvision.transforms as T
    from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights
    _TORCH_OK = True
except ImportError:
    _TORCH_OK = False

try:
    import timm
    _TIMM_OK = True
except ImportError:
    _TIMM_OK = False

try:
    import clip as openai_clip
    _CLIP_OK = True
except ImportError:
    _CLIP_OK = False

_DEFAULT_WEIGHT_EFFNET  = 0.50
_DEFAULT_WEIGHT_XCEP    = 0.35
_DEFAULT_WEIGHT_CLIP    = 0.15

_LR_HEAD_PATH = _BACKEND_DIR / "configs" / "agent_lr_heads.json"
_DEFAULT_LR_RAW_WEIGHTS: Tuple[float, float, float] = (
    -17.339988885470565,
    -16.174011859898727,
    101.9485808023007,
)
_DEFAULT_LR_RAW_INTERCEPT: float = -34.90229806149984


def _load_visual_lr_head() -> Tuple[Tuple[float, float, float], float]:
    try:
        if _LR_HEAD_PATH.exists():
            with open(_LR_HEAD_PATH, "r", encoding="utf-8") as f:
                data = json.load(f).get("visual", {})
            rw = data.get("raw_weights")
            rb = data.get("raw_intercept")
            if rw and len(rw) == 3 and rb is not None:
                return (float(rw[0]), float(rw[1]), float(rw[2])), float(rb)
    except Exception as exc:
        logger.warning(f"[visual] Failed loading LR head from {_LR_HEAD_PATH}: {exc}")
    return _DEFAULT_LR_RAW_WEIGHTS, _DEFAULT_LR_RAW_INTERCEPT

_FLAG_TEXTURE_THR       = 0.60
_FLAG_COMPRESS_THR      = 0.55
_FLAG_SEMANTIC_THR      = 0.50
_FLAG_LOW_FACE_THR      = 0.30

_CLIP_REAL_PROMPTS  = [
    "a real human face",
    "a genuine photograph of a person",
    "a natural human face photo",
]
_CLIP_FAKE_PROMPTS  = [
    "a deepfake face",
    "an AI-generated human face",
    "a GAN synthesized face",
    "a digitally manipulated face",
]


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD  = (0.229, 0.224, 0.225)

class VisualAgent(BaseAgent):
    """
    Agent 1 — Visual Evidence.

    Inputs used from PreprocessedData:
        data.face_crops_224      : List[np.ndarray]  BGR 224x224
        data.face_detected_mask  : List[bool]        True = real face
        data.timestamps          : List[float]       seconds

    Returns AgentResult with:
        score            : weighted average across 3 models
        confidence       : based on face coverage & model agreement
        frame_scores     : per-frame, aligned to face_crops_224
        frame_timestamps : copied from data.timestamps
        flags            : e.g. ["face_texture_anomaly", "compression_artifacts"]
        metadata         : per-model scores, face coverage stats
    """

    @property
    def name(self) -> str:
        return "visual"

    @property
    def weight(self) -> float:
        return float(self._cfg.get("weight", 0.30))

    def __init__(self, config_path: Optional[Path] = None):
        if config_path:
            super().__init__(config_path)
        else:
            super().__init__()

        # Safe config fetching using helper
        models_cfg = self._get_cfg("models", {})
        effnet_cfg = models_cfg.get("primary", {})
        xcep_cfg   = models_cfg.get("secondary", {})
        clip_cfg   = models_cfg.get("tertiary", {})

        self._w_effnet : float = float(effnet_cfg.get("weight", _DEFAULT_WEIGHT_EFFNET))
        self._w_xcep   : float = float(xcep_cfg.get("weight", _DEFAULT_WEIGHT_XCEP))
        self._w_clip   : float = float(clip_cfg.get("weight", _DEFAULT_WEIGHT_CLIP))
        self._lr_weights, self._lr_intercept = _load_visual_lr_head()

        self._device: str = self._resolve_device()
        self._batch_size: int = int(self._get_cfg("batch_size", 8))

        self._models_loaded   = False
        self._effnet          = None
        self._xcep            = None
        self._clip_model      = None
        self._clip_preprocess = None
        self._clip_real_feats = None
        self._clip_fake_feats = None
        self._img_transform   = None

        logger.info(
            f"[{self.name}] VisualAgent initialized | device={self._device} "
            f"| w_effnet={self._w_effnet} w_xcep={self._w_xcep} w_clip={self._w_clip} "
            f"| batch={self._batch_size}"
        )
    def _resolve_device(self) -> str:
        """Pick inference device from BaseAgent.device — no module-level torch."""
        system_device = self.device.lower()
        if system_device in ("directml", "dml"):
            return "dml"
        if system_device == "cuda" and _TORCH_OK:
            import torch  
            if torch.cuda.is_available():
                return "cuda"
        return "cpu"

    def _ensure_models_loaded(self):
        """Load all three models on first inference call."""
        if self._models_loaded:
            return

        if not _TORCH_OK:
            raise ImportError(
                "PyTorch not installed. Run: pip install torch torchvision"
            )

        logger.info(f"[{self.name}] Loading models on device={self._device} ...")

        self._img_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ])

        self._effnet = self._load_efficientnet()
        self._xcep   = self._load_xceptionnet()
        (
            self._clip_model,
            self._clip_preprocess,
            self._clip_real_feats,
            self._clip_fake_feats,
        ) = self._load_clip()

        self._models_loaded = True   # only set True after ALL models attempted
        logger.info(f"[{self.name}] All models loaded.")

    def _load_efficientnet(self):
        import torch
        import torch.nn as nn
        weights = EfficientNet_B4_Weights.IMAGENET1K_V1
        model = efficientnet_b4(weights=weights)
        in_features = model.classifier[1].in_features
        torch.manual_seed(42)
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(in_features, 1),
            nn.Sigmoid(),
        )
        device = self._get_torch_device()
        model = model.to(device).eval()
        logger.debug(f"[{self.name}] EfficientNet-B4 loaded → {device}")
        return model

    def _load_xceptionnet(self):
        if not _TIMM_OK:
            logger.warning(f"[{self.name}] timm missing — XceptionNet disabled.")
            return None
        import torch
        import torch.nn as nn
        model = timm.create_model("xception", pretrained=True)
        in_features = model.fc.in_features
        torch.manual_seed(43)
        model.fc = nn.Sequential(
            nn.Linear(in_features, 1),
            nn.Sigmoid(),
        )
        device = self._get_torch_device()
        model = model.to(device).eval()
        logger.debug(f"[{self.name}] XceptionNet loaded → {device}")
        return model

    def _load_clip(self):
        if not _CLIP_OK:
            logger.warning(f"[{self.name}] openai-clip missing — CLIP disabled.")
            return None, None, None, None
        import torch
        clip_model, preprocess = openai_clip.load("ViT-B/32", device="cpu")
        clip_model.eval()

        def encode_texts(prompts: List[str]):
            tokens = openai_clip.tokenize(prompts)
            with torch.no_grad():
                feats = clip_model.encode_text(tokens)
                feats = feats / feats.norm(dim=-1, keepdim=True)
            return feats

        real_feats = encode_texts(_CLIP_REAL_PROMPTS)
        fake_feats = encode_texts(_CLIP_FAKE_PROMPTS)
        logger.debug(f"[{self.name}] CLIP ViT-B/32 loaded → cpu")
        return clip_model, preprocess, real_feats, fake_feats

    def _get_torch_device(self):
        import torch
        if self._device == "dml":
            try:
                import torch_directml
                return torch_directml.device()
            except ImportError:
                logger.warning(
                    f"[{self.name}] torch-directml not installed — falling back to CPU."
                )
                return torch.device("cpu")
        if self._device == "cuda":
            return torch.device("cuda")
        return torch.device("cpu")

    def analyze(self, data: PreprocessedData) -> AgentResult:
        """
        Main inference method.

        Steps:
          1. Validate inputs — skip gracefully if no face crops
          2. Load models (lazy, first call only)
          3. Run EfficientNet-B4, XceptionNet, CLIP
          4. Weighted merge per frame
          5. Apply face_detected_mask (discount fallback frames)
          6. Compute final score, confidence, flags, metadata
          7. Assign timestamps
          8. Return AgentResult
        """
        result = AgentResult(agent_name=self.name, score=0.5)

        # 1. Validate
        if not data.face_crops_224:
            result.skipped    = True
            result.skip_reason = "no_face_crops"
            logger.warning(f"[{self.name}] No face crops — skipping.")
            return result

        crops      : List[np.ndarray] = data.face_crops_224
        mask       : List[bool]       = data.face_detected_mask or [True] * len(crops)
        n_frames   : int              = len(crops)
        valid_faces: int              = sum(mask)
        face_ratio : float            = valid_faces / max(n_frames, 1)

        logger.info(
            f"[{self.name}] Running on {n_frames} crops | face_coverage={face_ratio:.1%} ({valid_faces} detected)"
        )

        # Skip gracefully if insufficient face coverage (mirrors temporal agent)
        if face_ratio < 0.15 or valid_faces < 2:
            result.skipped     = True
            result.skip_reason = "insufficient_face_coverage"
            logger.info(
                f"[{self.name}] Insufficient face coverage ({face_ratio:.1%}, {valid_faces} faces) — skipping."
            )
            return result

        # 2. Load models
        try:
            self._ensure_models_loaded()
        except Exception as exc:
            result.error = f"model_load_failed: {exc}"
            return result

        # 3. Inference on detected faces ONLY (exclude fallback full-frames)
        detected_indices = [i for i, is_face in enumerate(mask) if is_face]
        detected_crops   = [crops[i] for i in detected_indices]

        effnet_scores = self._run_efficientnet(detected_crops)
        xcep_scores   = self._run_xceptionnet(detected_crops)
        clip_scores   = self._run_clip(detected_crops)

        # 4. Learned logistic-regression head per detected face frame & video mean
        w0, w1, w2 = self._lr_weights
        b = self._lr_intercept

        frame_scores: List[float] = []
        for i in range(len(detected_crops)):
            e = effnet_scores[i] if effnet_scores else 0.5
            x = xcep_scores[i]   if xcep_scores   else 0.5
            c = clip_scores[i]   if clip_scores    else 0.5
            logit_i = float(np.clip(w0 * e + w1 * x + w2 * c + b, -30.0, 30.0))
            prob_i = float(1.0 / (1.0 + np.exp(-logit_i)))
            frame_scores.append(float(np.clip(prob_i, 0.0, 1.0)))

        eff_mean  = float(np.mean(effnet_scores)) if effnet_scores else 0.5
        xcep_mean = float(np.mean(xcep_scores))   if xcep_scores   else 0.5
        clip_mean = float(np.mean(clip_scores))   if clip_scores   else 0.5

        if detected_crops:
            logit = float(np.clip(w0 * eff_mean + w1 * xcep_mean + w2 * clip_mean + b, -30.0, 30.0))
            final_score = float(np.clip(1.0 / (1.0 + np.exp(-logit)), 0.0, 1.0))
        else:
            final_score = 0.5

        # 6. Confidence — face coverage x model agreement
        model_means = [
            float(np.mean(s))
            for s in [effnet_scores, xcep_scores, clip_scores] if s
        ]
        # FIX 3: clip model_agreement so it never goes negative in metadata
        model_agreement = (
            float(np.clip(1.0 - float(np.std(model_means)), 0.0, 1.0))
            if len(model_means) > 1 else 0.7
        )
        confidence = float(np.clip(face_ratio * 0.5 + model_agreement * 0.5, 0.0, 1.0))

        # Flags
        fallback_ratio = 1.0 - face_ratio
        flags: List[str] = []
        if effnet_scores and float(np.mean(effnet_scores)) > _FLAG_TEXTURE_THR:
            flags.append("face_texture_anomaly")
        if xcep_scores and float(np.mean(xcep_scores)) > _FLAG_COMPRESS_THR:
            flags.append("compression_artifacts")
        if clip_scores and float(np.mean(clip_scores)) > _FLAG_SEMANTIC_THR:
            flags.append("semantic_mismatch")
        if face_ratio < _FLAG_LOW_FACE_THR:
            flags.append("low_face_coverage")
        if fallback_ratio > 0.40:
            flags.append("fallback_frames_high")

        # Metadata
        metadata: Dict[str, Any] = {
            "n_frames"         : n_frames,
            "face_coverage"    : round(face_ratio, 4),
            "fallback_ratio"   : round(fallback_ratio, 4),
            "effnet_mean"      : round(eff_mean, 4) if effnet_scores else None,
            "xcep_mean"        : round(xcep_mean, 4) if xcep_scores else None,
            "clip_mean"        : round(clip_mean, 4) if clip_scores else None,
            "feature_vector"   : [eff_mean, xcep_mean, clip_mean],
            "model_agreement"  : round(model_agreement, 4),
            "effnet_available" : bool(effnet_scores),
            "xcep_available"   : bool(xcep_scores),
            "clip_available"   : bool(clip_scores),
        }

        # 7. Timestamps — aligned to detected face frames
        timestamps: List[float] = []
        raw_ts = data.timestamps or data.temporal_timestamps or []
        for idx in detected_indices:
            if idx < len(raw_ts):
                timestamps.append(raw_ts[idx])
            else:
                timestamps.append(round(idx * 0.033, 3))

        # 8. Build result
        result.score            = final_score
        result.confidence       = confidence
        result.frame_scores     = frame_scores
        result.frame_timestamps = timestamps
        result.flags            = flags
        result.metadata         = metadata

        logger.info(
            f"[{self.name}] Done | score={final_score:.4f} "
            f"| confidence={confidence:.4f} | flags={flags}"
        )
        return result

    def extract_features(self, data: PreprocessedData) -> Optional[List[float]]:
        """
        Return the unrounded 3-element sub-model feature vector
        [effnet_mean, xcep_mean, clip_mean] across detected faces, or None if skipped.
        """
        res = self.run(data)
        if res.skipped or not res.metadata:
            return None
        vec = res.metadata.get("feature_vector")
        return [float(v) for v in vec] if vec is not None else None

    # ------------------------------------------------------------------
    # Model inference helpers
    # ------------------------------------------------------------------

    def _run_efficientnet(self, crops: List[np.ndarray]) -> List[float]:
        if self._effnet is None:
            return []
        import torch
        import cv2
        scores: List[float] = []
        device = self._get_torch_device()
        for batch_start in range(0, len(crops), self._batch_size):
            batch_crops = crops[batch_start: batch_start + self._batch_size]
            tensors = [
                self._img_transform(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                for bgr in batch_crops
            ]
            batch_tensor = torch.stack(tensors).to(device)
            with torch.no_grad():
                out = self._effnet(batch_tensor)
                batch_scores = out.squeeze(1).cpu().numpy()
            scores.extend(batch_scores.tolist())
        return scores

    def _run_xceptionnet(self, crops: List[np.ndarray]) -> List[float]:
        if self._xcep is None:
            return []
        import torch
        import cv2
        scores: List[float] = []
        device = self._get_torch_device()
        for batch_start in range(0, len(crops), self._batch_size):
            batch_crops = crops[batch_start: batch_start + self._batch_size]
            tensors = [
                self._img_transform(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                for bgr in batch_crops
            ]
            batch_tensor = torch.stack(tensors).to(device)
            with torch.no_grad():
                out = self._xcep(batch_tensor)
                batch_scores = out.squeeze(1).cpu().numpy()
            scores.extend(batch_scores.tolist())
        return scores

    def _run_clip(self, crops: List[np.ndarray]) -> List[float]:
        if self._clip_model is None or self._clip_preprocess is None:
            return []
        import torch
        from PIL import Image
        import cv2
        scores: List[float] = []
        # Pre-compute mean text embeddings (done once per call, cheap)
        real_mean = self._clip_real_feats.mean(dim=0, keepdim=True)
        real_mean = real_mean / real_mean.norm(dim=-1, keepdim=True)
        fake_mean = self._clip_fake_feats.mean(dim=0, keepdim=True)
        fake_mean = fake_mean / fake_mean.norm(dim=-1, keepdim=True)
        for batch_start in range(0, len(crops), self._batch_size):
            batch_crops = crops[batch_start: batch_start + self._batch_size]
            pil_imgs = [
                self._clip_preprocess(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                for bgr in batch_crops
            ]
            batch_tensor = torch.stack(pil_imgs)   # CPU — CLIP always on CPU
            with torch.no_grad():
                img_feats = self._clip_model.encode_image(batch_tensor)
                img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
                real_sim  = (img_feats @ real_mean.T).squeeze(1)
                fake_sim  = (img_feats @ fake_mean.T).squeeze(1)
                fake_prob = fake_sim / (real_sim + fake_sim + 1e-8)
            scores.extend(fake_prob.cpu().numpy().tolist())
        return scores


# ====================================================================
# CLI smoke-test  —  python agents/visual_agent.py
# ====================================================================

if __name__ == "__main__":
    import numpy as np
    from dataclasses import dataclass, field as dc_field

    print("\n── VisualAgent Smoke Test ──────────────────────────────────")

    @dataclass
    class _FakePreprocessed:
        face_crops_224       : list = dc_field(default_factory=list)
        face_detected_mask   : list = dc_field(default_factory=list)
        frame_timestamps     : list = dc_field(default_factory=list)
        timestamps           : list = dc_field(default_factory=list)
        temporal_timestamps  : list = dc_field(default_factory=list)
        raw_frames           : list = dc_field(default_factory=list)
        error                : str  = ""
        source_path          : str  = "smoke_test"
        total_temporal_frames: int  = 10
        total_sampled_frames : int  = 10

    rng = np.random.default_rng(42)
    fake_crops = [
        rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
        for _ in range(10)
    ]
    fake_mask = [True] * 7 + [False] * 3
    fake_ts   = [i * 0.033 for i in range(10)]

    data = _FakePreprocessed(
        face_crops_224     = fake_crops,
        face_detected_mask = fake_mask,
        timestamps         = fake_ts,
    )

    agent = VisualAgent()

    print("\n[1] Running with 10 synthetic face crops (7 real + 3 fallback) ...")
    t0     = time.perf_counter()
    result = agent.run(data)
    elapsed = time.perf_counter() - t0

    print(f"\n── AgentResult ───────────────────────────────────────────────")
    print(f"  agent_name       : {result.agent_name}")
    print(f"  score            : {result.score:.4f}")
    print(f"  confidence       : {result.confidence:.4f}")
    print(f"  label            : {result.label}")
    print(f"  frame_scores     : {[round(s, 3) for s in result.frame_scores]}")
    print(f"  frame_timestamps : {[round(t, 3) for t in result.frame_timestamps]}")
    print(f"  flags            : {result.flags}")
    print(f"  skipped          : {result.skipped}")
    print(f"  error            : {result.error}")
    print(f"  inference_time_s : {elapsed:.3f}s")
    print(f"  is_valid         : {result.is_valid}")
    if result.metadata:
        print(f"\n── Metadata ──────────────────────────────────────────────────")
        for k, v in result.metadata.items():
            print(f"  {k:<22}: {v}")

    print()

    print("[2] Empty crops test (expect skip) ...")
    empty_data = _FakePreprocessed()
    empty_data.total_temporal_frames = 0
    empty_data.total_sampled_frames  = 0
    result2 = agent.run(empty_data)
    assert result2.skipped, "Expected skipped=True for empty crops"
    print(f"  skipped={result2.skipped}, error='{result2.error}', skip_reason='{result2.skip_reason}'  ✅")

    print("\n[3] Low face coverage test (<20% detected faces, expect skip) ...")
    low_face_data = _FakePreprocessed(
        face_crops_224     = fake_crops,
        face_detected_mask = [True] + [False] * 9,  # 1/10 = 10%
        timestamps         = fake_ts,
    )
    result3 = agent.run(low_face_data)
    assert result3.skipped, "Expected skipped=True for low face coverage"
    assert result3.skip_reason == "insufficient_face_coverage", f"Expected insufficient_face_coverage, got {result3.skip_reason}"
    print(f"  skipped={result3.skipped}, error='{result3.error}', skip_reason='{result3.skip_reason}'  ✅")

    print()
    print("✅ visual_agent.py smoke test passed")
    print()

