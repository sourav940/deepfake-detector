from __future__ import annotations

import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml
from loguru import logger

# Ensure backend/ is importable when running directly
_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from core.preprocessor import PreprocessedData

_DEFAULT_CONFIG_PATH = _BACKEND_DIR / "configs" / "config.yaml"


def _load_config(path: Path = _DEFAULT_CONFIG_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"config.yaml not found at {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# =============================================================
# AGENT RESULT — Standard output for every agent
# =============================================================

@dataclass
class AgentResult:
    """
    Standard output container returned by every agent's run() call.

    Fusion layer only sees AgentResult — it never touches agent internals.

    score:
        0.0 = definitely REAL
        1.0 = definitely DEEPFAKE
        0.5 = uncertain

    confidence:
        How sure the agent is about its own score.
        High score + high confidence = strong deepfake signal.
        High score + low confidence  = uncertain, fusion discounts it.

    frame_scores:
        Per-frame deepfake probability — used by report generator
        to draw the timeline chart showing WHEN anomalies occur.

    frame_timestamps:
        Timestamps (seconds) aligned 1:1 with frame_scores.
        Agent 4 uses these for phoneme-to-frame sync alignment.

    flags:
        Specific anomalies this agent detected.
        e.g. ["eye_blink_missing", "gan_grid_artifacts", "lip_sync_offset_120ms"]
        Fusion layer and report generator use flags for human-readable explanation.

    metadata:
        Agent-specific debug info — model names used, intermediate scores,
        sub-model votes, timing breakdown. Not used by fusion, only for reports.
    """

    # Required fields
    agent_name: str                               # "visual", "temporal", etc.
    score: float                                  # Overall deepfake score [0.0 - 1.0]

    # Optional but strongly recommended
    confidence: float = 0.5                       # Agent certainty [0.0 - 1.0]
    frame_scores: list[float] = field(default_factory=list)
    frame_timestamps: list[float] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    # Status
    skipped: bool = False        # True if agent was skipped (e.g. no audio for Agent 4)
    skip_reason: str = ""        # Why it was skipped
    error: Optional[str] = None  # Set if agent crashed internally

    # Timing
    inference_time_s: float = 0.0

    def __post_init__(self):
        # Hard clamp — agents should never return outside [0, 1]
        self.score      = float(np.clip(self.score, 0.0, 1.0))
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))

    @property
    def label(self) -> str:
        """Human-readable label based on score threshold."""
        if self.score >= 0.70:
            return "DEEPFAKE"
        if self.score >= 0.40:
            return "SUSPICIOUS"
        return "REAL"

    @property
    def is_valid(self) -> bool:
        """False if agent errored or was skipped — fusion layer excludes these."""
        return not self.skipped and self.error is None


# =============================================================
# BASE AGENT — Abstract base class
# =============================================================

class BaseAgent(ABC):
    """
    Abstract base class every detection agent inherits from.

    Subclass contract:
      1. Implement `name`    property  → return agent's string key
      2. Implement `weight`  property  → return fusion weight (0.0 - 1.0)
      3. Implement `analyze` method    → run detection, return AgentResult

    DO NOT override `run()` — it handles timing, validation, and error catching.
    Just implement `analyze()` with your detection logic.

    Example minimal agent:
        class MyAgent(BaseAgent):
            @property
            def name(self) -> str:
                return "my_agent"

            @property
            def weight(self) -> float:
                return 0.20

            def analyze(self, data: PreprocessedData) -> AgentResult:
                score = run_my_model(data.face_crops_224)
                return AgentResult(agent_name=self.name, score=score)
    """

    def __init__(self, config_path: Path = _DEFAULT_CONFIG_PATH):
        self._cfg_full = _load_config(config_path)
        # Each agent gets its own section: cfg["agents"]["visual"] etc.
        self._cfg: dict = (
            self._cfg_full
            .get("agents", {})
            .get(self.name, {})
        )
        self._system_cfg: dict = self._cfg_full.get("system", {})
        self.device: str = self._system_cfg.get("device", "directml").lower()

        logger.info(
            f"[{self.name}] Agent initialized | "
            f"weight={self.weight:.2f} | device={self.device}"
        )

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Unique string key for this agent.
        Must match the key in config.yaml agents section.
        e.g. "visual", "temporal", "frequency", "audio", "universal"
        """
        ...

    @property
    @abstractmethod
    def weight(self) -> float:
        """
        Default fusion weight for this agent [0.0 - 1.0].
        All agent weights should sum to ~1.0 across the ensemble.

        Defaults from architecture:
          visual    = 0.40
          temporal  = 0.25
          frequency = 0.20
          audio     = 0.15
        """
        ...

    @abstractmethod
    def analyze(self, data: PreprocessedData) -> AgentResult:
        """
        Core detection logic — implement this in every agent.

        Args:
            data: PreprocessedData from Preprocessor.run()
                  Use the right streams per agent:
                    Agent 1 → data.face_crops_224, data.face_detected_mask
                    Agent 2 → data.face_bboxes, data.face_rois, data.temporal_timestamps
                    Agent 3 → data.raw_frames  (native resolution — DO NOT resize)
                    Agent 4 → data.lip_crops, data.audio_array, data.temporal_timestamps
                    Agent 5 → data.full_frames_224

        Returns:
            AgentResult with score, confidence, frame_scores, flags, metadata.
            DO NOT raise exceptions — catch internally and set result.error.
        """
        ...

    # ----------------------------------------------------------
    # Template method — DO NOT override in subclasses
    # ----------------------------------------------------------

    def run(self, data: PreprocessedData) -> AgentResult:
        """
        Main entry point called by the Orchestrator.

        Wraps analyze() with:
          - Input validation
          - Timing measurement
          - Top-level exception catching
          - Logging

        Never call analyze() directly — always call run().
        """
        t_start = time.perf_counter()

        logger.info(f"[{self.name}] Starting analysis")

        # ── Upstream error propagation ─────────────────────────
        if data.error:
            logger.warning(
                f"[{self.name}] Skipping — upstream PreprocessedData error: {data.error}"
            )
            return AgentResult(
                agent_name=self.name,
                score=0.5,
                skipped=True,
                skip_reason=f"upstream_error: {data.error}",
                inference_time_s=0.0,
            )

        # ── Empty data check ───────────────────────────────────
        skip = self._check_required_data(data)
        if skip:
            logger.warning(f"[{self.name}] Skipping — {skip}")
            return AgentResult(
                agent_name=self.name,
                score=0.5,
                skipped=True,
                skip_reason=skip,
                inference_time_s=0.0,
            )

        # ── Run agent detection ────────────────────────────────
        try:
            result = self.analyze(data)
        except Exception as e:
            elapsed = round(time.perf_counter() - t_start, 3)
            logger.error(
                f"[{self.name}] analyze() raised unhandled exception: {e}",
                exc_info=True,
            )
            return AgentResult(
                agent_name=self.name,
                score=0.5,
                confidence=0.0,
                error=str(e),
                inference_time_s=elapsed,
            )

        # ── Stamp timing ───────────────────────────────────────
        result.inference_time_s = round(time.perf_counter() - t_start, 3)

        # ── Validate result ────────────────────────────────────
        result = self._validate_result(result, data)

        logger.info(
            f"[{self.name}] Done | score={result.score:.3f} | "
            f"confidence={result.confidence:.3f} | label={result.label} | "
            f"flags={result.flags} | {result.inference_time_s:.2f}s"
        )

        return result

    # ----------------------------------------------------------
    # Shared utilities (available to all agents via self._*)
    # ----------------------------------------------------------

    def _check_required_data(self, data: PreprocessedData) -> str:
        """
        Check that the data streams this agent needs are non-empty.
        Returns a skip_reason string if data is insufficient, else "".

        Agents can override this to add their own checks.
        Default check: at least some frames must exist.
        """
        if data.total_temporal_frames == 0 and data.total_sampled_frames == 0:
            return "no_frames_available"
        return ""

    def _validate_result(
        self,
        result: AgentResult,
        data: PreprocessedData,
    ) -> AgentResult:
        """
        Post-analyze sanity checks.
        - Clamps score and confidence to [0, 1]
        - Verifies frame_scores length matches frame_timestamps length
        - Fills frame_timestamps from data if agent left it empty
        """
        result.score      = float(np.clip(result.score, 0.0, 1.0))
        result.confidence = float(np.clip(result.confidence, 0.0, 1.0))

        # If agent provided frame_scores but no timestamps → fill from data
        if result.frame_scores and not result.frame_timestamps:
            if data.timestamps and len(data.timestamps) >= len(result.frame_scores):
                result.frame_timestamps = list(data.timestamps[: len(result.frame_scores)])
            elif data.temporal_timestamps and len(data.temporal_timestamps) >= len(result.frame_scores):
                result.frame_timestamps = list(
                    data.temporal_timestamps[: len(result.frame_scores)]
                )

        # Trim mismatched lengths safely
        if result.frame_scores and result.frame_timestamps:
            min_len = min(len(result.frame_scores), len(result.frame_timestamps))
            if min_len < len(result.frame_scores):
                logger.debug(
                    f"[{self.name}] frame_scores/timestamps length mismatch — trimming to {min_len}"
                )
                result.frame_scores      = result.frame_scores[:min_len]
                result.frame_timestamps  = result.frame_timestamps[:min_len]

        return result

    @staticmethod
    def _normalize_scores(scores: list[float] | np.ndarray) -> list[float]:
        """
        Normalize a list of raw model outputs to [0.0, 1.0].
        Uses min-max normalization. If all values equal, returns 0.5 for all.

        Use this when your model returns logits or arbitrary-range floats.
        """
        arr = np.asarray(scores, dtype=np.float32)
        mn, mx = arr.min(), arr.max()
        if mx - mn < 1e-8:
            return [0.5] * len(arr)
        normalized = (arr - mn) / (mx - mn)
        return normalized.tolist()

    @staticmethod
    def _weighted_mean(
        scores: list[float] | np.ndarray,
        weights: Optional[list[float] | np.ndarray] = None,
    ) -> float:
        """
        Collapse per-frame scores to a single overall score.
        Uses weighted mean if weights provided, else simple mean.

        Args:
            scores:  Per-frame deepfake probabilities [0.0 - 1.0]
            weights: Optional per-frame weights (e.g. detection confidence)

        Returns:
            Single float in [0.0, 1.0]
        """
        arr = np.asarray(scores, dtype=np.float32)
        if len(arr) == 0:
            return 0.5

        if weights is not None:
            w = np.asarray(weights, dtype=np.float32)
            w_sum = w.sum()
            if w_sum < 1e-8:
                return float(arr.mean())
            return float(np.dot(arr, w) / w_sum)

        return float(arr.mean())

    @staticmethod
    def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
        """Hard clamp value to [lo, hi]."""
        return float(max(lo, min(hi, value)))

    def _get_cfg(self, key: str, default: Any = None) -> Any:
        """
        Read a value from this agent's config section.

        config.yaml:
          agents:
            visual:
              threshold: 0.5     ← self._get_cfg("threshold", 0.5)
              ensemble_weights: [0.5, 0.35, 0.15]
        """
        return self._cfg.get(key, default)


# =============================================================
# SKIP RESULT HELPER — convenience function for agents
# =============================================================

def skip_result(agent_name: str, reason: str) -> AgentResult:
    """
    Convenience function to return a skip result from inside analyze().

    Usage in an agent:
        if data.audio_array is None:
            return skip_result(self.name, "no_audio_in_video")
    """
    return AgentResult(
        agent_name=agent_name,
        score=0.5,
        confidence=0.0,
        skipped=True,
        skip_reason=reason,
    )


def error_result(agent_name: str, error: str) -> AgentResult:
    """
    Convenience function to return an error result from inside analyze().

    Usage in an agent:
        try:
            ...
        except SomeSpecificError as e:
            return error_result(self.name, str(e))
    """
    return AgentResult(
        agent_name=agent_name,
        score=0.5,
        confidence=0.0,
        error=error,
    )


# =============================================================
# CLI SMOKE TEST
# =============================================================

if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stdout, level="DEBUG")

    # Create a minimal concrete agent just to verify the base class works
    class _SmokeTestAgent(BaseAgent):
        @property
        def name(self) -> str:
            return "smoke_test"

        @property
        def weight(self) -> float:
            return 1.0

        def analyze(self, data: PreprocessedData) -> AgentResult:
            dummy_scores = [float(np.random.rand()) for _ in range(5)]
            return AgentResult(
                agent_name=self.name,
                score=self._weighted_mean(dummy_scores),
                confidence=0.9,
                frame_scores=dummy_scores,
                flags=["test_flag"],
                metadata={"model": "smoke_test_v1", "frames_analyzed": 5},
            )

    # Build a minimal PreprocessedData with no error
    dummy_data = PreprocessedData(
        file_path="test.mp4",
        file_name="test.mp4",
        total_temporal_frames=10,
        total_sampled_frames=5,
        fps=30.0,
        effective_fps=30.0,
    )

    agent  = _SmokeTestAgent()
    result = agent.run(dummy_data)

    print("\n── AgentResult ───────────────────────────────────")
    print(f"  agent_name       : {result.agent_name}")
    print(f"  score            : {result.score:.4f}")
    print(f"  confidence       : {result.confidence:.4f}")
    print(f"  label            : {result.label}")
    print(f"  frame_scores     : {[round(s, 3) for s in result.frame_scores]}")
    print(f"  flags            : {result.flags}")
    print(f"  skipped          : {result.skipped}")
    print(f"  error            : {result.error}")
    print(f"  inference_time_s : {result.inference_time_s:.3f}s")
    print(f"  is_valid         : {result.is_valid}")
    print()

    # Test skip path
    dummy_data.error = "simulated_upstream_error"
    skipped = agent.run(dummy_data)
    print(f"  Skip test — skipped={skipped.skipped}, reason='{skipped.skip_reason}'")
    print()

    # Test utility methods
    raw = [0.1, 0.9, 0.5, 0.8, 0.2]
    normed = BaseAgent._normalize_scores(raw)
    wmean  = BaseAgent._weighted_mean(raw, weights=[1, 2, 1, 2, 1])
    print(f"  _normalize_scores({raw})")
    print(f"    → {[round(x, 3) for x in normed]}")
    print(f"  _weighted_mean({raw}, weights=[1,2,1,2,1])")
    print(f"    → {wmean:.4f}")
    print()
    print("✅ base_agent.py smoke test passed")

