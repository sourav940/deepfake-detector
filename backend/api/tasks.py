"""
backend/api/tasks.py
====================
Celery task definitions for asynchronous deepfake detection.

Executes DeepfakePipeline on background worker process with DirectML acceleration.
Guarantees temporary file cleanup on disk and structured ERROR output on failure.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict

from celery.signals import worker_process_init
from loguru import logger

# Ensure backend root is in sys.path
_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from api.celery_app import celery_app
from core.pipeline import DeepfakePipeline

_CONFIG_PATH = _BACKEND_DIR / "configs" / "config.yaml"

# Module-level pipeline singleton (loaded once per worker process)
_pipeline_instance: DeepfakePipeline | None = None


def get_pipeline() -> DeepfakePipeline:
    """Return or initialize the singleton DeepfakePipeline instance."""
    global _pipeline_instance
    if _pipeline_instance is None:
        logger.info("[worker] Initializing DeepfakePipeline singleton in worker process...")
        _pipeline_instance = DeepfakePipeline(config_path=_CONFIG_PATH)
        logger.info(f"[worker] Pipeline ready | device={_pipeline_instance.device}")
    return _pipeline_instance


@worker_process_init.connect
def on_worker_process_init(**kwargs: Any) -> None:
    """Optionally preload the pipeline singleton when a worker process starts."""
    try:
        get_pipeline()
    except Exception as exc:
        logger.warning(f"[worker] Preload pipeline on worker init encountered: {exc}")


@celery_app.task(bind=True, name="api.tasks.analyze_video")
def analyze_video(
    self,
    temp_path: str,
    original_filename: str | None = None,
) -> Dict[str, Any]:
    """
    Background worker task to analyze a media file.

    Args:
        temp_path: Absolute or relative path to the temporary upload file on disk.
        original_filename: Optional original filename from client upload for reporting.

    Returns:
        Structured pipeline result dictionary (or verdict: "ERROR" on failure).
    """
    t0 = time.perf_counter()
    path_obj = Path(temp_path).resolve()
    file_label = original_filename or path_obj.name

    logger.info(f"[worker] Task {self.request.id} started: '{file_label}' (temp: {path_obj.name})")

    try:
        pipeline = get_pipeline()
        result = pipeline.run(str(path_obj))

        # Restore human-readable client filename
        result["file"] = file_label

        logger.info(
            f"[worker] Task {self.request.id} completed | verdict={result.get('verdict')} "
            f"| score={result.get('score')} | time={result.get('total_time_s')}s"
        )
        return result

    except Exception as exc:
        logger.exception(f"[worker] Task {self.request.id} encountered unexpected exception: {exc}")
        return DeepfakePipeline._error_output(
            file_label,
            f"Worker task error: {exc}",
            t0,
            "worker",
        )

    finally:
        # Guarantee temporary upload file is deleted from disk regardless of success or failure
        if path_obj.exists():
            try:
                path_obj.unlink()
                logger.debug(f"[worker] Cleaned up temporary file: {path_obj.name}")
            except Exception as del_err:
                logger.warning(f"[worker] Could not delete temp file '{path_obj}': {del_err}")
