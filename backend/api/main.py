"""
backend/api/main.py
===================
FastAPI service exposing DeepfakePipeline asynchronously via Celery + Redis.

Endpoints:
    GET  /health          - Service status, device, and Redis connectivity
    POST /analyze         - Multi-part media upload (enqueues async job, returns HTTP 202)
    GET  /status/{job_id} - Job execution status and full forensic verdict payload
    GET  /report/{job_id} - Download forensic PDF analysis report

Usage:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Set

import redis
import uvicorn
import yaml
from celery.result import AsyncResult
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from loguru import logger

# Ensure backend root is in sys.path
_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from api.celery_app import celery_app
from api.report import generate_report_pdf
from api.tasks import analyze_video
from core.pipeline import DeepfakePipeline

_CONFIG_PATH = _BACKEND_DIR / "configs" / "config.yaml"


def _load_app_config(config_path: Path = _CONFIG_PATH) -> Dict[str, Any]:
    """Load settings from config.yaml."""
    try:
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
    except Exception as exc:
        logger.warning(f"[api] Could not load config from {config_path}: {exc}")
    return {}


CFG = _load_app_config()
API_CFG = CFG.get("api", {})
VIDEO_CFG = CFG.get("video", {})
IMAGE_CFG = CFG.get("image", {})
CELERY_CFG = CFG.get("celery", {})

# Supported formats from master config
SUPPORTED_VIDEO_FORMATS: Set[str] = set(
    VIDEO_CFG.get("supported_formats", [".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"])
)
SUPPORTED_IMAGE_FORMATS: Set[str] = set(
    IMAGE_CFG.get("supported_formats", [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"])
)
ALL_SUPPORTED_FORMATS: Set[str] = SUPPORTED_VIDEO_FORMATS | SUPPORTED_IMAGE_FORMATS

# Upload size limits from api / video config
MAX_UPLOAD_SIZE_MB: float = float(
    API_CFG.get("upload", {}).get(
        "max_file_size_mb",
        VIDEO_CFG.get("max_file_size_mb", 500),
    )
)
MAX_UPLOAD_BYTES: int = int(MAX_UPLOAD_SIZE_MB * 1024 * 1024)

# Temp storage directory
UPLOAD_DIR = (_BACKEND_DIR / API_CFG.get("upload", {}).get("temp_dir", "./uploads")).resolve()
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Lightweight pipeline descriptor for device detection and error templates
pipeline_instance: DeepfakePipeline = DeepfakePipeline(config_path=_CONFIG_PATH)


def _check_redis() -> bool:
    """Check whether Redis broker is reachable."""
    broker_url = CELERY_CFG.get("broker_url", "redis://localhost:6379/0")
    try:
        r = redis.from_url(broker_url, socket_timeout=1.0, socket_connect_timeout=1.0)
        return bool(r.ping())
    except Exception:
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize resources on startup."""
    logger.info("[api] Starting Deepfake Detector API (Async Queue Mode) ...")
    logger.info(f"[api] Supported formats: {sorted(ALL_SUPPORTED_FORMATS)}")
    logger.info(f"[api] Max upload size: {MAX_UPLOAD_SIZE_MB:.1f} MB")
    logger.info(f"[api] Upload temp directory: {UPLOAD_DIR}")
    redis_status = "connected" if _check_redis() else "unreachable"
    logger.info(f"[api] Redis status: {redis_status}")
    logger.info(f"[api] Inference device: {pipeline_instance.device}")

    yield

    logger.info("[api] Shutting down Deepfake Detector API ...")


app = FastAPI(
    title="Deepfake Detector API",
    description="Multi-agent deepfake detection pipeline powered by LangGraph, Celery, and Redis",
    version="2.1.0",
    lifespan=lifespan,
)

# Configure CORS
cors_origins = API_CFG.get(
    "cors_origins",
    ["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:5173"],
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    """Health, device, and Redis connectivity check endpoint."""
    device = pipeline_instance.device if pipeline_instance else "unknown"
    redis_ok = _check_redis()
    return {
        "status": "ok" if redis_ok else "degraded",
        "device": device,
        "redis": "reachable" if redis_ok else "unreachable",
        "redis_connected": redis_ok,
    }


@app.post("/analyze")
async def analyze_video_endpoint(file: UploadFile = File(...)) -> JSONResponse:
    """
    Accept an uploaded media file, stream to a temporary location, enqueue
    an asynchronous Celery task, and immediately return HTTP 202 with job_id.
    """
    t0 = time.perf_counter()
    original_filename = file.filename or "unknown"
    ext = Path(original_filename).suffix.lower()

    logger.info(f"[api] POST /analyze received: {original_filename}")

    # 1. Format validation
    if not ext or ext not in ALL_SUPPORTED_FORMATS:
        msg = f"Format '{ext}' not supported. Supported: {sorted(ALL_SUPPORTED_FORMATS)}"
        logger.warning(f"[api] Rejected '{original_filename}': {msg}")
        return JSONResponse(
            status_code=400,
            content=DeepfakePipeline._error_output(original_filename, msg, t0, "validate"),
        )

    # 2. Stream to temporary file while enforcing max upload size
    temp_file = None
    temp_path: Path | None = None
    bytes_written = 0
    enqueued = False

    try:
        temp_file = tempfile.NamedTemporaryFile(
            dir=str(UPLOAD_DIR),
            suffix=ext,
            delete=False,
        )
        temp_path = Path(temp_file.name)

        chunk_size = 1024 * 1024  # 1MB chunk
        while True:
            chunk = await file.read(chunk_size)
            if not chunk:
                break
            bytes_written += len(chunk)
            if bytes_written > MAX_UPLOAD_BYTES:
                msg = f"File size ({bytes_written / (1024 * 1024):.1f}MB) exceeds limit of {MAX_UPLOAD_SIZE_MB}MB"
                logger.warning(f"[api] Rejected '{original_filename}': {msg}")
                return JSONResponse(
                    status_code=400,
                    content=DeepfakePipeline._error_output(original_filename, msg, t0, "validate"),
                )
            temp_file.write(chunk)

        temp_file.flush()
        temp_file.close()

        logger.debug(
            f"[api] Saved temp file: {temp_path.name} ({bytes_written / (1024 * 1024):.2f}MB)"
        )

        # 3. Enqueue Celery task
        try:
            task = analyze_video.delay(str(temp_path), original_filename)
            enqueued = True
            logger.info(f"[api] Enqueued job {task.id} for '{original_filename}' | temp={temp_path.name}")

            # Register job in Redis for lookup validation
            try:
                broker_url = CELERY_CFG.get("broker_url", "redis://localhost:6379/0")
                r_broker = redis.from_url(broker_url, socket_timeout=1.0)
                r_broker.set(f"job_registered:{task.id}", "1", ex=86400)
            except Exception as reg_err:
                logger.warning(f"[api] Could not register job tracking key for {task.id}: {reg_err}")

            return JSONResponse(
                status_code=202,
                content={"job_id": task.id, "status": "queued"},
            )
        except Exception as queue_exc:
            logger.error(f"[api] Failed to enqueue job for '{original_filename}': {queue_exc}")
            # If enqueueing fails (e.g. Redis down), clean up temp file immediately
            if temp_path is not None and temp_path.exists():
                try:
                    temp_path.unlink()
                    logger.debug(f"[api] Deleted temp file after enqueue failure: {temp_path.name}")
                except Exception as del_err:
                    logger.warning(f"[api] Could not delete temp file '{temp_path}': {del_err}")

            return JSONResponse(
                status_code=503,
                content=DeepfakePipeline._error_output(
                    original_filename,
                    f"Job queue unavailable: {queue_exc}",
                    t0,
                    "enqueue",
                ),
            )

    except Exception as exc:
        logger.exception(f"[api] Unexpected exception in /analyze for '{original_filename}': {exc}")
        return JSONResponse(
            status_code=500,
            content=DeepfakePipeline._error_output(
                original_filename, str(exc), t0, "unexpected"
            ),
        )

    finally:
        if temp_file is not None and not temp_file.closed:
            try:
                temp_file.close()
            except Exception:
                pass

        # Only delete temp file if it was NOT successfully enqueued (task owns cleanup once enqueued)
        if not enqueued and temp_path is not None and temp_path.exists():
            try:
                temp_path.unlink()
                logger.debug(f"[api] Deleted un-enqueued temp file: {temp_path.name}")
            except Exception as del_err:
                logger.warning(f"[api] Could not delete temp file '{temp_path}': {del_err}")


@app.get("/status/{job_id}")
async def get_job_status(job_id: str) -> JSONResponse:
    """
    Check the status of an asynchronous analysis job.
    Returns queued | running | done | failed.
    When done or failed, includes the full pipeline result dictionary unchanged.
    """
    try:
        async_res = AsyncResult(job_id, app=celery_app)
        state = async_res.state

        logger.debug(f"[api] GET /status/{job_id} -> Celery state={state}")

        if state in ("PENDING", "RECEIVED"):
            return JSONResponse(
                status_code=200,
                content={"job_id": job_id, "status": "queued"},
            )

        if state in ("STARTED", "RETRY"):
            return JSONResponse(
                status_code=200,
                content={"job_id": job_id, "status": "running"},
            )

        if state == "SUCCESS":
            result_data = async_res.result
            if isinstance(result_data, dict):
                is_error = result_data.get("verdict") == "ERROR"
                status = "failed" if is_error else "done"
                content = {
                    "job_id": job_id,
                    "status": status,
                    "result": result_data,
                    **result_data,
                }
                content["job_id"] = job_id
                content["status"] = status
                return JSONResponse(status_code=200, content=content)
            else:
                return JSONResponse(
                    status_code=200,
                    content={"job_id": job_id, "status": "done", "result": result_data},
                )

        if state == "FAILURE":
            error_msg = str(async_res.result)
            err_dict = DeepfakePipeline._error_output(job_id, error_msg, 0.0, "celery")
            content = {
                "job_id": job_id,
                "status": "failed",
                "result": err_dict,
                **err_dict,
            }
            content["job_id"] = job_id
            content["status"] = "failed"
            return JSONResponse(status_code=200, content=content)

        # Unrecognized custom state
        return JSONResponse(
            status_code=200,
            content={"job_id": job_id, "status": state.lower()},
        )

    except Exception as exc:
        logger.exception(f"[api] Error retrieving status for job {job_id}: {exc}")
        return JSONResponse(
            status_code=500,
            content=DeepfakePipeline._error_output(job_id, str(exc), 0.0, "status"),
        )


@app.get("/report/{job_id}")
async def get_job_report(job_id: str):
    """
    Generate and stream a forensic PDF report for a completed analysis job.

    Returns:
        HTTP 200: Streamed PDF file attachment
        HTTP 404: If job_id is unknown/not found
        HTTP 409: If job is still queued or running
        HTTP 500: If report generation fails
    """
    logger.info(f"[api] GET /report/{job_id} requested")
    try:
        async_res = AsyncResult(job_id, app=celery_app)
        state = async_res.state
        logger.debug(f"[api] GET /report/{job_id} -> Celery state={state}")

        # Distinguish unknown vs queued when state is PENDING / RECEIVED
        if state in ("PENDING", "RECEIVED"):
            broker_url = CELERY_CFG.get("broker_url", "redis://localhost:6379/0")
            r_broker = redis.from_url(broker_url, socket_timeout=1.0)
            is_registered = bool(r_broker.exists(f"job_registered:{job_id}"))

            if not is_registered:
                logger.warning(f"[api] GET /report/{job_id} -> Unknown job_id (404)")
                return JSONResponse(
                    status_code=404,
                    content=DeepfakePipeline._error_output(
                        job_id, f"Job '{job_id}' not found", 0.0, "report_lookup"
                    ),
                )

            logger.warning(f"[api] GET /report/{job_id} -> Job is still queued (409)")
            return JSONResponse(
                status_code=409,
                content={
                    "job_id": job_id,
                    "status": "queued",
                    "error": "Report unavailable: job is still queued",
                },
            )

        if state in ("STARTED", "RETRY"):
            logger.warning(f"[api] GET /report/{job_id} -> Job is still running (409)")
            return JSONResponse(
                status_code=409,
                content={
                    "job_id": job_id,
                    "status": "running",
                    "error": "Report unavailable: job is still running",
                },
            )

        if state == "SUCCESS":
            result_data = async_res.result
            if not isinstance(result_data, dict):
                result_data = {
                    "verdict": "ERROR",
                    "error": str(result_data),
                    "error_stage": "task",
                    "file": job_id,
                }

            logger.info(f"[api] Generating PDF report for completed job {job_id}")
            pdf_buffer = generate_report_pdf(result_data)
            headers = {
                "Content-Disposition": f'attachment; filename="report_{job_id}.pdf"',
            }
            return Response(
                content=pdf_buffer.getvalue(),
                media_type="application/pdf",
                headers=headers,
            )

        if state == "FAILURE":
            error_msg = str(async_res.result)
            err_dict = DeepfakePipeline._error_output(job_id, error_msg, 0.0, "celery")
            logger.info(f"[api] Generating PDF report for failed job {job_id}")
            pdf_buffer = generate_report_pdf(err_dict)
            headers = {
                "Content-Disposition": f'attachment; filename="report_{job_id}.pdf"',
            }
            return Response(
                content=pdf_buffer.getvalue(),
                media_type="application/pdf",
                headers=headers,
            )

        # Unrecognized custom state
        logger.warning(f"[api] GET /report/{job_id} -> Incomplete state '{state}' (409)")
        return JSONResponse(
            status_code=409,
            content={
                "job_id": job_id,
                "status": state.lower(),
                "error": f"Report unavailable: job is {state.lower()}",
            },
        )

    except Exception as exc:
        logger.exception(f"[api] Error generating report for job {job_id}: {exc}")
        return JSONResponse(
            status_code=500,
            content=DeepfakePipeline._error_output(job_id, str(exc), 0.0, "report"),
        )


if __name__ == "__main__":
    host = API_CFG.get("host", "0.0.0.0")
    port = int(API_CFG.get("port", 8000))
    reload = bool(API_CFG.get("reload", False))
    workers = int(API_CFG.get("workers", 1))

    logger.info(f"[api] Launching uvicorn on {host}:{port} ...")
    uvicorn.run("api.main:app", host=host, port=port, reload=reload, workers=workers)
