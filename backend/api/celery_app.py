"""
backend/api/celery_app.py
=========================
Celery application instance configured from configs/config.yaml.

Usage:
    celery -A api.celery_app worker --pool=solo --loglevel=info
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import yaml
from celery import Celery
from loguru import logger

# Ensure backend root is in sys.path
_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

_CONFIG_PATH = _BACKEND_DIR / "configs" / "config.yaml"


def _load_config(config_path: Path = _CONFIG_PATH) -> Dict[str, Any]:
    """Load settings from config.yaml."""
    try:
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
    except Exception as exc:
        logger.warning(f"[celery] Could not load config from {config_path}: {exc}")
    return {}


CFG = _load_config()
CELERY_CFG = CFG.get("celery", {})

broker_url = CELERY_CFG.get("broker_url", "redis://localhost:6379/0")
result_backend = CELERY_CFG.get("result_backend", "redis://localhost:6379/1")
result_expires_s = int(CELERY_CFG.get("result_expires_s", 3600))

app = Celery(
    "deepfake_detector",
    broker=broker_url,
    backend=result_backend,
    include=["api.tasks"],
)

app.conf.update(
    result_expires=result_expires_s,
    task_track_started=True,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
)

celery_app = app

logger.info(
    f"[celery] Celery app initialized | broker={broker_url} | backend={result_backend} | expires={result_expires_s}s"
)
