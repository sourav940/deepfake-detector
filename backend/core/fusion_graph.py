from __future__ import annotations

import operator
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional, TypedDict

import numpy as np
import yaml
from loguru import logger

# Ensure backend/ is on sys.path whether run from root or subfolder
_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from agents.base_agent import AgentResult, BaseAgent
from core.preprocessor import PreprocessedData

try:
    from langgraph.graph import END, START, StateGraph
    _LANGGRAPH_OK = True
except ImportError:
    _LANGGRAPH_OK = False
    logger.warning("[fusion] langgraph not installed — using sequential fallback runner.")


# =============================================================
# CONFIG LOADING
# =============================================================

_DEFAULT_CONFIG_PATH = _BACKEND_DIR / "configs" / "config.yaml"


def _load_config(path: Path = _DEFAULT_CONFIG_PATH) -> dict:
    if not path.exists():
        logger.warning(f"[fusion] config.yaml not found at {path} — using built-in defaults.")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# =============================================================
# DEFAULT WEIGHTS & THRESHOLDS (Fallback if config.yaml missing)
# =============================================================

_DEFAULT_WEIGHTS: Dict[str, float] = {
    "visual":    0.30,
    "temporal":  0.20,
    "frequency": 0.20,
    "audio":     0.15,
    "universal": 0.15,
}

_DEFAULT_NO_FACE_WEIGHTS: Dict[str, float] = {
    "visual":    0.20,
    "temporal":  0.00,
    "frequency": 0.25,
    "audio":     0.15,
    "universal": 0.40,
}

_DEFAULT_NO_AUDIO_WEIGHTS: Dict[str, float] = {
    "visual":    0.35,
    "temporal":  0.25,
    "frequency": 0.20,
    "audio":     0.00,
    "universal": 0.20,
}

_DEFAULT_IMAGE_WEIGHTS: Dict[str, float] = {
    "visual":    0.35,
    "temporal":  0.00,
    "frequency": 0.30,
    "audio":     0.00,
    "universal": 0.35,
}


# =============================================================
# OUTPUT DATA MODEL — FusionResult
# =============================================================

@dataclass
class FusionResult:
    """Final fused output returned to the API, report generator, and frontend."""

    score:               float                     # Final deepfake probability [0.0 - 1.0]
    confidence:          float                     # Numeric certainty [0.0 - 1.0]
    confidence_level:    str                       # "HIGH" | "MEDIUM" | "LOW"
    label:               str                       # "FAKE" | "UNCERTAIN" | "REAL"
    verdict:             str                       # Alias for label (frontend convenience)
    weight_profile_used: str                       # "standard" | "no_face" | "no_audio" | "image"
    disagreement_std:    float                     # Std dev across active agent scores
    agent_scores:        Dict[str, float]          = field(default_factory=dict)
    agent_confidences:   Dict[str, float]          = field(default_factory=dict)
    effective_weights:   Dict[str, float]          = field(default_factory=dict)
    active_agents:       List[str]                 = field(default_factory=list)
    skipped_agents:      Dict[str, str]            = field(default_factory=dict)
    flags:               List[str]                 = field(default_factory=list)
    timeline_timestamps: List[float]               = field(default_factory=list)
    timeline_scores:     List[float]               = field(default_factory=list)
    agent_metadata:      Dict[str, Dict[str, Any]] = field(default_factory=dict)
    total_inference_s:   float                     = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# =============================================================
# LANGGRAPH STATE
# =============================================================

class FusionState(TypedDict, total=False):
    """Shared state passed between LangGraph nodes."""
    data:             PreprocessedData
    visual_result:    Optional[AgentResult]
    temporal_result:  Optional[AgentResult]
    frequency_result: Optional[AgentResult]
    audio_result:     Optional[AgentResult]
    universal_result: Optional[AgentResult]
    final_result:     Optional[Dict[str, Any]]
    errors:           Annotated[List[str], operator.add]


# =============================================================
# FUSION ENGINE CLASS
# =============================================================

class FusionLayer:
    """
    Config-driven multi-agent fusion calculator.
    Can be used standalone (`FusionLayer().fuse(...)`) or inside LangGraph.
    """

    def __init__(self, config_path: Path = _DEFAULT_CONFIG_PATH) -> None:
        self._cfg_full = _load_config(config_path)
        fusion_cfg = self._cfg_full.get("fusion", {})
        agents_cfg = self._cfg_full.get("agents", {})

        # Thresholds from config.yaml
        self.fake_threshold: float = float(fusion_cfg.get("fake_threshold", 0.65))
        self.real_threshold: float = float(fusion_cfg.get("real_threshold", 0.35))

        # Disagreement std thresholds
        self.high_disagreement_std: float = float(fusion_cfg.get("high_disagreement_std", 0.30))
        self.med_disagreement_std:  float = float(fusion_cfg.get("med_disagreement_std", 0.15))

        # Base weights from agents.<name>.weight in config.yaml
        self.base_weights: Dict[str, float] = {
            name: float(agents_cfg.get(name, {}).get("weight", default_w))
            for name, default_w in _DEFAULT_WEIGHTS.items()
        }

        # Content-aware weight override tables from config.yaml
        self.no_face_weights: Dict[str, float] = {
            k: float(v) for k, v in fusion_cfg.get("no_face_weights", _DEFAULT_NO_FACE_WEIGHTS).items()
        }
        self.no_audio_weights: Dict[str, float] = {
            k: float(v) for k, v in fusion_cfg.get("no_audio_weights", _DEFAULT_NO_AUDIO_WEIGHTS).items()
        }
        self.image_weights: Dict[str, float] = {
            k: float(v) for k, v in fusion_cfg.get("image_weights", _DEFAULT_IMAGE_WEIGHTS).items()
        }

        logger.info(
            f"[fusion] FusionLayer initialized | "
            f"fake_thr={self.fake_threshold} real_thr={self.real_threshold} | "
            f"base_weights={self.base_weights}"
        )

    # ----------------------------------------------------------
    # Weight Profile Selection
    # ----------------------------------------------------------

    def select_weight_profile(
        self,
        data: Optional[PreprocessedData],
    ) -> tuple[Dict[str, float], str]:
        """
        Select context-appropriate weight profile based on PreprocessedData:
          - Static image          -> image_weights
          - Low face coverage     -> no_face_weights (< 30% face detection rate)
          - Missing audio track   -> no_audio_weights
          - Standard video        -> base_weights
        """
        if data is None:
            return dict(self.base_weights), "standard"

        is_video       = getattr(data, "is_video", True)
        has_audio      = getattr(data, "has_audio", True)
        detection_rate = getattr(data, "detection_rate", 1.0)
        face_count     = getattr(data, "face_detected_count", 1)

        if not is_video:
            return dict(self.image_weights), "image"

        if face_count == 0 or detection_rate < 0.30:
            return dict(self.no_face_weights), "no_face"

        if not has_audio:
            return dict(self.no_audio_weights), "no_audio"

        return dict(self.base_weights), "standard"

    # ----------------------------------------------------------
    # Timeline Alignment Helper
    # ----------------------------------------------------------

    @staticmethod
    def _build_fused_timeline(
        active_results: Dict[str, AgentResult],
        effective_weights: Dict[str, float],
        data: Optional[PreprocessedData],
        fallback_score: float,
    ) -> tuple[List[float], List[float]]:
        """
        Interpolate per-frame scores from active agents onto a unified
        reference timestamp grid for the frontend timeline chart.
        """
        ref_ts: List[float] = []
        if data is not None:
            if getattr(data, "timestamps", None):
                ref_ts = list(data.timestamps)
            elif getattr(data, "temporal_timestamps", None):
                ref_ts = list(data.temporal_timestamps)

        if not ref_ts:
            for r in active_results.values():
                if r.frame_timestamps:
                    ref_ts = list(r.frame_timestamps)
                    break

        if not ref_ts:
            return [], []

        ref_arr = np.asarray(ref_ts, dtype=np.float64)
        fused_timeline = np.zeros(len(ref_arr), dtype=np.float64)
        weight_sum = 0.0

        for name, r in active_results.items():
            w = effective_weights.get(name, 0.0)
            if w <= 0.0 or not r.frame_scores:
                continue

            scores_arr = np.asarray(r.frame_scores, dtype=np.float64)
            if r.frame_timestamps and len(r.frame_timestamps) == len(scores_arr) and len(scores_arr) > 1:
                ts_arr = np.asarray(r.frame_timestamps, dtype=np.float64)
                interp_scores = np.interp(ref_arr, ts_arr, scores_arr)
            elif len(scores_arr) == len(ref_arr):
                interp_scores = scores_arr
            else:
                interp_scores = np.full(len(ref_arr), float(r.score), dtype=np.float64)

            fused_timeline += w * interp_scores
            weight_sum += w

        if weight_sum > 1e-8:
            fused_timeline /= weight_sum
        else:
            fused_timeline.fill(fallback_score)

        fused_timeline = np.clip(fused_timeline, 0.0, 1.0)
        return (
            [round(float(t), 3) for t in ref_arr],
            [round(float(s), 4) for s in fused_timeline],
        )

    # ----------------------------------------------------------
    # Main Fusion Logic
    # ----------------------------------------------------------

    def fuse(
        self,
        agent_results: Dict[str, Optional[AgentResult]],
        data: Optional[PreprocessedData] = None,
    ) -> FusionResult:
        """
        Combine agent results into a calibrated FusionResult.
        Excludes any agent where `result is None` or `not result.is_valid`.
        """
        raw_weights, profile_name = self.select_weight_profile(data)

        active: Dict[str, AgentResult] = {}
        skipped: Dict[str, str] = {}

        for name, r in agent_results.items():
            if r is None:
                skipped[name] = "not_run"
            elif not r.is_valid:
                reason = r.skip_reason or (f"error:{r.error}" if r.error else "invalid")
                skipped[name] = reason
            elif raw_weights.get(name, 0.0) <= 0.0:
                skipped[name] = f"zero_weight_in_{profile_name}_profile"
            else:
                active[name] = r

        logger.debug(
            f"[fusion] profile={profile_name} | "
            f"active={list(active.keys())} | skipped={skipped}"
        )

        # Handle edge case: all agents skipped or failed
        if not active:
            logger.error("[fusion] All agents skipped or failed — returning UNCERTAIN.")
            all_flags = ["all_agents_skipped"] + [
                f"{k}_skipped:{reason}" for k, reason in skipped.items()
            ]
            return FusionResult(
                score=0.5,
                confidence=0.0,
                confidence_level="LOW",
                label="UNCERTAIN",
                verdict="UNCERTAIN",
                weight_profile_used=profile_name,
                disagreement_std=0.0,
                skipped_agents=skipped,
                flags=sorted(set(all_flags)),
            )

        # Confidence-modulated weight redistribution:
        # Agents with higher self-confidence carry proportionally stronger weight,
        # while maintaining exact base weight ratios when confidences are equal.
        weighted_conf: Dict[str, float] = {}
        for name, r in active.items():
            base_w = raw_weights.get(name, _DEFAULT_WEIGHTS.get(name, 0.20))
            conf_factor = max(float(r.confidence), 0.10)
            weighted_conf[name] = base_w * conf_factor

        total_w = sum(weighted_conf.values())
        effective_weights = {
            name: w / total_w for name, w in weighted_conf.items()
        }

        # Weighted ensemble score
        fused_score = sum(
            active[name].score * effective_weights[name]
            for name in active
        )
        fused_score = float(np.clip(fused_score, 0.0, 1.0))

        # Inter-agent disagreement (standard deviation across active scores)
        active_scores_list = [r.score for r in active.values()]
        disagreement_std = (
            float(np.std(active_scores_list))
            if len(active_scores_list) > 1
            else 0.0
        )

        # Base confidence = weighted mean of active agent confidences
        base_conf = sum(
            active[name].confidence * effective_weights[name]
            for name in active
        )

        # Penalize confidence for skipped agents & high inter-agent disagreement
        expected_active = sum(1 for w in raw_weights.values() if w > 0.0)
        missing_expected = max(0, expected_active - len(active))
        skip_penalty = missing_expected * 0.06
        disagreement_penalty = (
            max(0.0, disagreement_std - self.med_disagreement_std) * 0.50
        )

        confidence = float(
            np.clip(base_conf - skip_penalty - disagreement_penalty, 0.10, 1.0)
        )

        # Categorical confidence level
        if disagreement_std > self.high_disagreement_std or confidence < 0.45:
            confidence_level = "LOW"
        elif disagreement_std > self.med_disagreement_std or confidence < 0.70:
            confidence_level = "MEDIUM"
        else:
            confidence_level = "HIGH"

        # Final verdict label
        if fused_score >= self.fake_threshold:
            label = "FAKE"
        elif fused_score < self.real_threshold:
            label = "REAL"
        else:
            label = "SUSPICIOUS"

        # Aggregate flags across active and skipped agents
        all_flags: List[str] = []
        for name, r in active.items():
            all_flags.extend(r.flags or [])
        if disagreement_std > self.high_disagreement_std:
            all_flags.append("high_agent_disagreement")
        for name, reason in skipped.items():
            if not reason.startswith("zero_weight"):
                all_flags.append(f"{name}_skipped:{reason}")

        # Collect scores, confidences, metadata, and total inference time
        agent_scores = {
            name: round(float(r.score), 4)
            for name, r in agent_results.items()
            if r is not None
        }
        agent_confidences = {
            name: round(float(r.confidence), 4)
            for name, r in agent_results.items()
            if r is not None
        }
        agent_metadata = {
            name: dict(r.metadata)
            for name, r in agent_results.items()
            if r is not None and r.metadata
        }
        total_inference_s = round(
            sum(float(r.inference_time_s) for r in agent_results.values() if r is not None),
            3,
        )

        timeline_ts, timeline_scores = self._build_fused_timeline(
            active_results=active,
            effective_weights=effective_weights,
            data=data,
            fallback_score=fused_score,
        )

        result = FusionResult(
            score=round(fused_score, 4),
            confidence=round(confidence, 4),
            confidence_level=confidence_level,
            label=label,
            verdict=label,
            weight_profile_used=profile_name,
            disagreement_std=round(disagreement_std, 4),
            agent_scores=agent_scores,
            agent_confidences=agent_confidences,
            effective_weights={k: round(v, 4) for k, v in effective_weights.items()},
            active_agents=list(active.keys()),
            skipped_agents=skipped,
            flags=sorted(set(all_flags)),
            timeline_timestamps=timeline_ts,
            timeline_scores=timeline_scores,
            agent_metadata=agent_metadata,
            total_inference_s=total_inference_s,
        )

        logger.info(
            f"[fusion] FINAL | score={result.score:.4f} | label={result.label} | "
            f"confidence={result.confidence:.4f} ({result.confidence_level}) | "
            f"profile={result.weight_profile_used} | active={result.active_agents}"
        )
        return result


# =============================================================
# LANGGRAPH NODES & BUILDER
# =============================================================

def intake_node(state: FusionState) -> Dict[str, Any]:
    """Validate incoming PreprocessedData and initialize result slots."""
    logger.info("[fusion] intake_node — validating PreprocessedData")

    data = state.get("data")
    errors: List[str] = []

    if data is None:
        errors.append("missing_preprocessed_data")
    else:
        if getattr(data, "error", None):
            errors.append(f"preprocessor_error:{data.error}")
        has_frames = bool(
            getattr(data, "raw_frames", None)
            or getattr(data, "face_crops_224", None)
            or getattr(data, "face_rois", None)
            or getattr(data, "full_frames_224", None)
        )
        if not has_frames:
            errors.append("no_frames")
            logger.warning("[fusion] No frames found in PreprocessedData")

    return {
        "visual_result":    None,
        "temporal_result":  None,
        "frequency_result": None,
        "audio_result":     None,
        "universal_result": None,
        "final_result":     None,
        "errors":           errors,
    }


def make_agent_node(agent: Optional[BaseAgent], state_key: str, agent_label: str):
    """
    Factory — creates a crash-safe LangGraph node function for an agent.
    Returns ONLY the updated state keys so it works in both sequential
    and parallel LangGraph topologies.
    """
    def node_fn(state: FusionState) -> Dict[str, Any]:
        if agent is None:
            logger.debug(f"[fusion] {agent_label} agent not provided — skipping")
            return {
                state_key: AgentResult(
                    agent_name=agent_label,
                    score=0.5,
                    confidence=0.0,
                    skipped=True,
                    skip_reason="agent_not_configured",
                )
            }

        logger.info(f"[fusion] Running {agent.name} agent ...")
        try:
            result = agent.run(state["data"])
            logger.info(
                f"[fusion] {agent.name} done | "
                f"score={result.score:.3f} skipped={result.skipped} error={result.error}"
            )
            return {state_key: result}
        except Exception as exc:
            logger.error(f"[fusion] {agent.name} crashed: {exc}")
            result = AgentResult(
                agent_name=agent.name,
                score=0.5,
                confidence=0.0,
                skipped=True,
                skip_reason=f"crashed:{exc}",
                error=str(exc),
            )
            return {
                state_key: result,
                "errors": [f"{agent.name}_crashed:{exc}"],
            }

    node_fn.__name__ = f"{state_key}_node"
    return node_fn


def make_fusion_node(fusion_layer: FusionLayer):
    """Create the terminal LangGraph node that fuses all 5 agent results."""
    def fusion_node(state: FusionState) -> Dict[str, Any]:
        logger.info("[fusion] fusion_node — combining agent scores")
        agent_results: Dict[str, Optional[AgentResult]] = {
            "visual":    state.get("visual_result"),
            "temporal":  state.get("temporal_result"),
            "frequency": state.get("frequency_result"),
            "audio":     state.get("audio_result"),
            "universal": state.get("universal_result"),
        }
        fused = fusion_layer.fuse(agent_results, data=state.get("data"))
        return {"final_result": fused.to_dict()}

    return fusion_node


class _SequentialGraphFallback:
    """Fallback runner with identical `.invoke()` API if LangGraph is unavailable."""

    def __init__(self, steps: List[Any]) -> None:
        self._steps = steps

    def invoke(self, initial_state: Dict[str, Any]) -> Dict[str, Any]:
        state: Dict[str, Any] = dict(initial_state)
        state.setdefault("errors", [])
        for step in self._steps:
            update = step(state)
            if "errors" in update and update["errors"]:
                state["errors"] = list(state.get("errors", [])) + list(update["errors"])
                update = {k: v for k, v in update.items() if k != "errors"}
            state.update(update)
        return state


def build_fusion_graph(
    visual_agent:    Optional[BaseAgent] = None,
    temporal_agent:  Optional[BaseAgent] = None,
    frequency_agent: Optional[BaseAgent] = None,
    universal_agent: Optional[BaseAgent] = None,
    audio_agent:     Optional[BaseAgent] = None,
    config_path:     Path = _DEFAULT_CONFIG_PATH,
    parallel:        bool = False,
):
    """
    Build and compile the 5-agent LangGraph fusion pipeline.

    Args:
        visual_agent:    Agent 1 (Visual Artifacts)
        temporal_agent:  Agent 2 (Temporal Consistency)
        frequency_agent: Agent 3 (Frequency Domain — optional for backward compat)
        universal_agent: Agent 5 (Universal AI Detector)
        audio_agent:     Agent 4 (Audio-Visual Sync)
        config_path:     Path to config.yaml
        parallel:        If True, fan-out from intake to all 5 agents in parallel.
                         Defaults to False (sequential) to prevent DirectML VRAM
                         contention on 4GB GPUs.
    """
    fusion_layer = FusionLayer(config_path=config_path)

    visual_node    = make_agent_node(visual_agent,    "visual_result",    "visual")
    temporal_node  = make_agent_node(temporal_agent,  "temporal_result",  "temporal")
    frequency_node = make_agent_node(frequency_agent, "frequency_result", "frequency")
    audio_node     = make_agent_node(audio_agent,     "audio_result",     "audio")
    universal_node = make_agent_node(universal_agent, "universal_result", "universal")
    fusion_node    = make_fusion_node(fusion_layer)

    if not _LANGGRAPH_OK:
        return _SequentialGraphFallback([
            intake_node,
            visual_node,
            temporal_node,
            frequency_node,
            universal_node,
            audio_node,
            fusion_node,
        ])

    builder = StateGraph(FusionState)

    builder.add_node("intake",    intake_node)
    builder.add_node("visual",    visual_node)
    builder.add_node("temporal",  temporal_node)
    builder.add_node("frequency", frequency_node)
    builder.add_node("universal", universal_node)
    builder.add_node("audio",     audio_node)
    builder.add_node("fusion",    fusion_node)

    if parallel:
        # Fan-out from intake -> all 5 agents -> fan-in to fusion
        builder.add_edge(START, "intake")
        for node_name in ("visual", "temporal", "frequency", "universal", "audio"):
            builder.add_edge("intake", node_name)
            builder.add_edge(node_name, "fusion")
        builder.add_edge("fusion", END)
    else:
        # GPU-safe sequential execution
        builder.add_edge(START,       "intake")
        builder.add_edge("intake",    "visual")
        builder.add_edge("visual",    "temporal")
        builder.add_edge("temporal",  "frequency")
        builder.add_edge("frequency", "universal")
        builder.add_edge("universal", "audio")
        builder.add_edge("audio",     "fusion")
        builder.add_edge("fusion",    END)

    graph = builder.compile()
    logger.info(f"[fusion] LangGraph 5-agent fusion graph compiled (parallel={parallel}) ✅")
    return graph


# =============================================================
# CLI SMOKE TEST
# Run: python -m core.fusion_graph  (or python core/fusion_graph.py)
# =============================================================

if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stdout, level="INFO")

    print("\n── Fusion Graph Smoke Test (5-Agent Architecture) ───────────────────")

    class DummyAgent:
        def __init__(
            self,
            name: str,
            score: float,
            confidence: float = 0.85,
            skipped: bool = False,
            skip_reason: str = "",
            error: Optional[str] = None,
            frame_scores: Optional[List[float]] = None,
        ):
            self.name = name
            self._score = score
            self._confidence = confidence
            self._skipped = skipped
            self._skip_reason = skip_reason
            self._error = error
            self._frame_scores = frame_scores or [score] * 5

        def run(self, data: PreprocessedData) -> AgentResult:
            return AgentResult(
                agent_name=self.name,
                score=self._score,
                confidence=self._confidence,
                frame_scores=self._frame_scores,
                frame_timestamps=list(data.timestamps),
                skipped=self._skipped,
                skip_reason=self._skip_reason,
                error=self._error,
                flags=[f"{self.name}_anomaly"] if self._score >= 0.65 else [],
                metadata={"dummy": True},
                inference_time_s=0.05,
            )

    def _make_dummy_data(
        is_video: bool = True,
        has_audio: bool = True,
        detection_rate: float = 0.90,
        face_count: int = 5,
    ) -> PreprocessedData:
        frames = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(5)]
        ts = [0.0, 0.25, 0.50, 0.75, 1.00]
        return PreprocessedData(
            file_path="test.mp4",
            file_name="test.mp4",
            is_video=is_video,
            has_audio=has_audio,
            total_sampled_frames=5,
            total_temporal_frames=5,
            timestamps=ts,
            temporal_timestamps=ts,
            raw_frames=frames,
            face_crops_224=frames,
            full_frames_224=frames,
            face_detected_count=face_count,
            detection_rate=detection_rate,
        )

    std_data = _make_dummy_data()

    # ── Test 1: All 5 agents active — FAKE ───────────────────────────────
    print("\n[1] All 5 agents active — high scores (expect FAKE + HIGH confidence) ...")
    graph = build_fusion_graph(
        visual_agent    = DummyAgent("visual",    0.85),
        temporal_agent  = DummyAgent("temporal",  0.78),
        frequency_agent = DummyAgent("frequency", 0.74),
        universal_agent = DummyAgent("universal", 0.80),
        audio_agent     = DummyAgent("audio",     0.70),
    )
    res1 = graph.invoke({"data": std_data, "errors": []})["final_result"]
    print(
        f"  score={res1['score']} | label={res1['label']} | "
        f"conf={res1['confidence']} ({res1['confidence_level']}) | "
        f"timeline_len={len(res1['timeline_scores'])}"
    )
    assert res1["label"] == "FAKE", f"Expected FAKE, got {res1['label']}"
    assert len(res1["active_agents"]) == 5
    assert len(res1["timeline_scores"]) == 5
    print("  ✅ 5-agent FAKE + timeline fusion confirmed")

    # ── Test 2: All 5 agents active — REAL ───────────────────────────────
    print("\n[2] All 5 agents active — low scores (expect REAL) ...")
    graph = build_fusion_graph(
        visual_agent    = DummyAgent("visual",    0.10),
        temporal_agent  = DummyAgent("temporal",  0.15),
        frequency_agent = DummyAgent("frequency", 0.12),
        universal_agent = DummyAgent("universal", 0.14),
        audio_agent     = DummyAgent("audio",     0.08),
    )
    res2 = graph.invoke({"data": std_data, "errors": []})["final_result"]
    print(
        f"  score={res2['score']} | label={res2['label']} | "
        f"conf={res2['confidence']} ({res2['confidence_level']})"
    )
    assert res2["label"] == "REAL", f"Expected REAL, got {res2['label']}"
    print("  ✅ REAL confirmed")

    # ── Test 3: Audio skipped + Frequency errored — weight redistributed ─
    print("\n[3] Audio skipped + Frequency errored (expect exclusion & redistribution) ...")
    graph = build_fusion_graph(
        visual_agent    = DummyAgent("visual",    0.82),
        temporal_agent  = DummyAgent("temporal",  0.76),
        frequency_agent = DummyAgent("frequency", 0.50, skipped=False, error="fft_failed"),
        universal_agent = DummyAgent("universal", 0.75),
        audio_agent     = DummyAgent("audio",     0.50, skipped=True, skip_reason="no_audio_track"),
    )
    res3 = graph.invoke({"data": std_data, "errors": []})["final_result"]
    print(
        f"  score={res3['score']} | label={res3['label']} | "
        f"active={res3['active_agents']} | skipped={res3['skipped_agents']}"
    )
    assert "audio" not in res3["active_agents"]
    assert "frequency" not in res3["active_agents"], "Errored agent must be excluded!"
    assert abs(sum(res3["effective_weights"].values()) - 1.0) < 1e-3
    print("  ✅ Skipped & errored agents excluded, weights sum to 1.0")

    # ── Test 4: Content-aware profile routing (No-Face video) ────────────
    print("\n[4] Content-aware weight override — no face detected (expect no_face profile) ...")
    no_face_data = _make_dummy_data(detection_rate=0.0, face_count=0)
    res4 = graph.invoke({"data": no_face_data, "errors": []})["final_result"]
    print(
        f"  profile={res4['weight_profile_used']} | "
        f"effective_weights={res4['effective_weights']}"
    )
    assert res4["weight_profile_used"] == "no_face"
    assert "temporal" not in res4["active_agents"]  # temporal has 0.0 weight in no_face profile
    assert res4["effective_weights"]["universal"] > res4["effective_weights"]["visual"]
    print("  ✅ no_face profile boosted UniversalAgent weight & zeroed TemporalAgent")

    # ── Test 5: High agent disagreement -> LOW confidence_level ──────────
    print("\n[5] High inter-agent disagreement (expect LOW confidence_level + flag) ...")
    graph = build_fusion_graph(
        visual_agent    = DummyAgent("visual",    0.95),
        temporal_agent  = DummyAgent("temporal",  0.05),
        frequency_agent = DummyAgent("frequency", 0.90),
        universal_agent = DummyAgent("universal", 0.10),
        audio_agent     = DummyAgent("audio",     0.50),
    )
    res5 = graph.invoke({"data": std_data, "errors": []})["final_result"]
    print(
        f"  score={res5['score']} | std={res5['disagreement_std']} | "
        f"conf_level={res5['confidence_level']} | flags={res5['flags']}"
    )
    assert res5["confidence_level"] == "LOW"
    assert "high_agent_disagreement" in res5["flags"]
    print("  ✅ Disagreement detected and flagged")

    # ── Test 6: Mid-range scores -> SUSPICIOUS ───────────────────────────
    print("\n[6] Mid-range scores (expect SUSPICIOUS) ...")
    graph = build_fusion_graph(
        visual_agent    = DummyAgent("visual",    0.50),
        temporal_agent  = DummyAgent("temporal",  0.48),
        frequency_agent = DummyAgent("frequency", 0.52),
        universal_agent = DummyAgent("universal", 0.51),
        audio_agent     = DummyAgent("audio",     0.45),
    )
    res6 = graph.invoke({"data": std_data, "errors": []})["final_result"]
    print(f"  score={res6['score']} | label={res6['label']}")
    assert res6["label"] == "SUSPICIOUS"
    print("  ✅ SUSPICIOUS confirmed")

    print("\n✅ fusion_graph.py smoke test passed!\n")
