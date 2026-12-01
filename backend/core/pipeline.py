"""
backend/core/pipeline.py
========================
Thin end-to-end orchestration layer:

    file_path
        -> VideoLoader().load(file_path)        -> VideoData
        -> Preprocessor().run(video_data)       -> PreprocessedData
        -> fusion_graph.invoke({...})           -> final_result (dict)
        -> output dict

This file contains NO frame extraction, face detection, audio extraction or
resize logic. All of that lives in video_loader.py / preprocessor.py.

Usage:
    from core.pipeline import DeepfakePipeline
    result = DeepfakePipeline().run("video.mp4")

CLI:
    python -m core.pipeline
    python -m core.pipeline path/to/video.mp4
"""

from __future__ import annotations

import gc
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import yaml
from loguru import logger

# Ensure backend/ is importable when running directly
_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from core.fusion_graph import build_fusion_graph
from core.preprocessor import Preprocessor
from core.video_loader import VideoLoader

_DEFAULT_CONFIG_PATH = _BACKEND_DIR / "configs" / "config.yaml"

# Warn (do not abort) when the temporal stream is this long — InsightFace,
# optical flow and FaceMesh all run per temporal frame and RAM grows linearly.
_LONG_VIDEO_TEMPORAL_FRAMES = 1500

# (state key / agent label, module path, class name) — order = load order
_AGENT_SPECS: list[tuple[str, str, str]] = [
    ("visual",    "agents.visual_agent",     "VisualAgent"),
    ("temporal",  "agents.temporal_agent",   "TemporalAgent"),
    ("frequency", "agents.frequency_agent",  "FrequencyAgent"),
    ("audio",     "agents.audio_sync_agent", "AudioSyncAgent"),
    ("universal", "agents.universal_agent",  "UniversalAgent"),
]


def _read_system_device(config_path: Path) -> str:
    """Read system.device from config.yaml (used for logging only —
    each agent / the Preprocessor reads the device from config itself)."""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return str(cfg.get("system", {}).get("device", "directml")).lower()
    except Exception as exc:
        logger.warning(f"[pipeline] Could not read system.device from config: {exc}")
        return "unknown"


class DeepfakePipeline:
    """File in, verdict out. Delegates everything to existing classes."""

    def __init__(self, config_path: Path = _DEFAULT_CONFIG_PATH) -> None:
        self._config_path = Path(config_path)
        self.device = _read_system_device(self._config_path)

        # Heavy objects are created lazily on first run()
        self._loader: Optional[VideoLoader] = None
        self._preprocessor: Optional[Preprocessor] = None
        self._graph = None
        self._agents_loaded: dict[str, bool] = {}

        self._check_insightface()
        logger.info(
            f"[pipeline] DeepfakePipeline initialized | device={self.device} "
            f"| config={self._config_path.name}"
        )

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _check_insightface() -> None:
        """Loud warning if InsightFace is missing: every video would then be
        routed to the 'no_face' weight profile (temporal weight = 0)."""
        import core.preprocessor as prep_module

        if not getattr(prep_module, "_INSIGHTFACE_AVAILABLE", False):
            logger.warning(
                "[pipeline] InsightFace NOT available — face detection is "
                "disabled, so every file will get detection_rate=0 and be "
                "routed to the 'no_face' profile. Install insightface in "
                "venv312 before trusting verdicts."
            )

    def _ensure_io(self) -> None:
        if self._loader is None:
            self._loader = VideoLoader()
        if self._preprocessor is None:
            self._preprocessor = Preprocessor(config_path=self._config_path)

    def _ensure_graph(self) -> None:
        if self._graph is None:
            self._build_graph()

    def _ensure_loaded(self) -> None:
        self._ensure_io()
        self._ensure_graph()

    def _load_agent(self, label: str, module_path: str, class_name: str):
        """Import + instantiate one agent. Any failure -> None (agent skipped
        by the fusion graph as 'agent_not_configured')."""
        try:
            module = importlib.import_module(module_path)
            agent = getattr(module, class_name)()
            self._agents_loaded[label] = True
            logger.info(f"[pipeline] {class_name} loaded")
            return agent
        except Exception as exc:
            self._agents_loaded[label] = False
            logger.warning(f"[pipeline] {class_name} unavailable — skipped: {exc}")
            return None

    def _build_graph(self) -> None:
        logger.info("[pipeline] Loading agents ...")
        agents = {
            label: self._load_agent(label, module_path, class_name)
            for label, module_path, class_name in _AGENT_SPECS
        }
        self._graph = build_fusion_graph(
            visual_agent=agents["visual"],
            temporal_agent=agents["temporal"],
            frequency_agent=agents["frequency"],
            universal_agent=agents["universal"],
            audio_agent=agents["audio"],
            config_path=self._config_path,
            parallel=False,  # sequential = safe for 4GB DirectML VRAM
        )
        loaded = [k for k, ok in self._agents_loaded.items() if ok]
        logger.info(f"[pipeline] Fusion graph ready | agents loaded={loaded}")

    # ------------------------------------------------------------------
    # Output builders
    # ------------------------------------------------------------------

    @staticmethod
    def _error_output(
        file_path: str,
        message: str,
        started_at: float,
        stage: str,
    ) -> dict[str, Any]:
        """Same keys as a success output so consumers never KeyError."""
        return {
            "verdict": "ERROR",
            "score": 0.5,
            "confidence": 0.0,
            "confidence_level": "LOW",
            "flags": [f"pipeline_error:{stage}"],
            "agent_scores": {},
            "agent_confidences": {},
            "effective_weights": {},
            "active_agents": [],
            "skipped_agents": {},
            "weight_profile": "none",
            "disagreement_std": 0.0,
            "timeline_timestamps": [],
            "timeline_scores": [],
            "total_time_s": round(time.perf_counter() - started_at, 2),
            "file": Path(file_path).name,
            "fps": 0.0,
            "duration_s": 0.0,
            "resolution": "0x0",
            "has_audio": False,
            "error": message,
            "error_stage": stage,
        }

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self, file_path: str) -> dict[str, Any]:
        """
        Analyze one video or image.

        Never raises for expected failures — returns verdict="ERROR" with
        `error` / `error_stage` set. Verdict values:
        FAKE | SUSPICIOUS | REAL | UNCERTAIN | ERROR
        """
        t0 = time.perf_counter()

        # Step 0 — fast path: validate file existence without loading models
        if not Path(file_path).exists():
            return self._error_output(
                file_path, f"File not found: {file_path}", t0, "load"
            )

        video_data = None
        preprocessed = None

        try:
            self._ensure_io()

            # Step 1 — load (PyAV: frames, raw frames, temporal frames, audio)
            logger.info(f"[pipeline] Step 1/3 — loading: {file_path}")
            video_data = self._loader.load(file_path)
            if video_data.error:
                logger.error(f"[pipeline] Load failed: {video_data.error}")
                return self._error_output(file_path, video_data.error, t0, "load")

            if len(video_data.temporal_frames) > _LONG_VIDEO_TEMPORAL_FRAMES:
                logger.warning(
                    f"[pipeline] Long input: {len(video_data.temporal_frames)} "
                    f"temporal frames — preprocessing and agents may be slow "
                    f"and memory-heavy."
                )

            # Step 2 — preprocess (InsightFace alignment, ROIs, lips, masks)
            logger.info("[pipeline] Step 2/3 — preprocessing")
            preprocessed = self._preprocessor.run(video_data)
            if preprocessed.error:
                logger.error(f"[pipeline] Preprocess failed: {preprocessed.error}")
                return self._error_output(
                    file_path, preprocessed.error, t0, "preprocess"
                )

            # Step 3 — agents + fusion
            logger.info("[pipeline] Step 3/3 — running agents + fusion")
            self._ensure_graph()
            state = self._graph.invoke({"data": preprocessed, "errors": []})
            final = state.get("final_result")
            if not final:
                return self._error_output(
                    file_path, "fusion returned no result", t0, "fusion"
                )

            output = {
                "verdict": final["verdict"],
                "score": final["score"],
                "confidence": final["confidence"],
                "confidence_level": final["confidence_level"],
                "flags": final["flags"],
                "agent_scores": final["agent_scores"],
                "agent_confidences": final.get("agent_confidences", {}),
                "effective_weights": final.get("effective_weights", {}),
                "active_agents": final["active_agents"],
                "skipped_agents": final["skipped_agents"],
                "weight_profile": final["weight_profile_used"],
                "disagreement_std": final["disagreement_std"],
                "timeline_timestamps": final["timeline_timestamps"],
                "timeline_scores": final["timeline_scores"],
                "total_time_s": round(time.perf_counter() - t0, 2),
                "file": Path(file_path).name,
                # Metadata passthrough
                "fps": float(video_data.fps),
                "duration_s": float(
                    video_data.analyzed_duration or video_data.duration_seconds
                ),
                "resolution": f"{video_data.width}x{video_data.height}",
                "has_audio": bool(preprocessed.has_audio),
                # Diagnostics
                "agent_metadata": final.get("agent_metadata", {}),
                "pipeline_errors": list(state.get("errors", [])),
                "timings_s": {
                    "load": video_data.load_time_seconds,
                    "preprocess": preprocessed.preprocess_time_s,
                    "agents": final.get("total_inference_s", 0.0),
                },
            }

            logger.info(
                f"[pipeline] VERDICT: {output['verdict']} | score={output['score']} "
                f"| confidence={output['confidence_level']} "
                f"| profile={output['weight_profile']} | {output['total_time_s']}s"
            )
            return output

        except Exception as exc:  # unexpected — keep the API contract
            logger.exception(f"[pipeline] Unexpected failure: {exc}")
            return self._error_output(file_path, str(exc), t0, "unexpected")

        finally:
            # Frame lists are large — release before the next request
            del video_data, preprocessed
            gc.collect()


# =============================================================
# CLI SMOKE TEST
# =============================================================

if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stdout, level="INFO")

    video_arg = sys.argv[1] if len(sys.argv) > 1 else None

    print("\n── Pipeline Smoke Test ───────────────────────────────────")

    print("\n[1] VideoLoader + Preprocessor chain ...")
    if video_arg:
        _loader = VideoLoader()
        _vd = _loader.load(video_arg)
        assert not _vd.error, f"VideoLoader error: {_vd.error}"
        _pd = Preprocessor(config_path=_DEFAULT_CONFIG_PATH).run(_vd)
        assert not _pd.error, f"Preprocessor error: {_pd.error}"
        print(
            f"  sampled={_pd.total_sampled_frames} temporal={_pd.total_temporal_frames} "
            f"| faces={_pd.face_detected_count} ({_pd.detection_rate:.1%}) "
            f"| audio={_pd.has_audio} | {_vd.width}x{_vd.height} @ {_vd.fps:.1f}fps"
        )
        print("  ✅ chain OK")
        del _vd, _pd, _loader
        gc.collect()
    else:
        print("  skipped — pass a video path to test the chain")

    print("\n[2] Pipeline init ...")
    pipeline = DeepfakePipeline()
    print(f"  device={pipeline.device}")
    print("  ✅ init OK (agents load lazily on first run)")

    print("\n[3] Error path — missing file (expect verdict=ERROR) ...")
    err = pipeline.run(str(_BACKEND_DIR / "__does_not_exist__.mp4"))
    assert err["verdict"] == "ERROR" and err["error_stage"] == "load", err
    print(f"  stage={err['error_stage']} | {err['error']}")
    print("  ✅ error path OK")

    print("\n[4] Full pipeline run ...")
    if video_arg:
        out = pipeline.run(video_arg)
        print(json.dumps(out, indent=2, default=str))
        print(f"\n  VERDICT={out['verdict']} score={out['score']} "
              f"conf={out['confidence_level']} time={out['total_time_s']}s")
    else:
        print("  skipped — run: python -m core.pipeline path/to/video.mp4")

    print("\n✅ Pipeline smoke test passed\n")
