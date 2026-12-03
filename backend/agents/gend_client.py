"""Subprocess client calling GenD_CLIP_L_14 in its isolated venv (.venv_gend)."""

from __future__ import annotations

import math
import subprocess
import time
from pathlib import Path

from loguru import logger

_AGENTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _AGENTS_DIR.parent
_REPO_ROOT = _BACKEND_DIR.parent

_DEFAULT_PYTHON = _BACKEND_DIR / "experiments" / "gend_test" / ".venv_gend" / "Scripts" / "python.exe"
_DEFAULT_SCRIPT = _BACKEND_DIR / "experiments" / "gend_test" / "score_single.py"


class GenDClient:
    """Shells out to `.venv_gend` to score one video with GenD_CLIP_L_14."""

    def __init__(
        self,
        python_exe: Path = _DEFAULT_PYTHON,
        script_path: Path = _DEFAULT_SCRIPT,
        timeout_s: float = 300.0,
    ) -> None:
        self.python_exe = Path(python_exe).resolve()
        self.script_path = Path(script_path).resolve()
        self.timeout_s = float(timeout_s)
        self.last_latency_s: float = 0.0

    @staticmethod
    def _resolve_video_path(video_path: str) -> Path:
        if not video_path or not str(video_path).strip():
            raise ValueError("no file_path available")
        raw = Path(str(video_path).strip())
        if raw.is_absolute():
            if not raw.exists():
                raise FileNotFoundError(f"Video file not found: {raw}")
            return raw.resolve()

        for base in (Path.cwd(), _BACKEND_DIR, _REPO_ROOT):
            candidate = (base / raw).resolve()
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Video file not found: {video_path}")

    def score(self, video_path: str) -> float:
        """Run isolated GenD scoring subprocess and return scalar fake probability."""
        resolved_video = self._resolve_video_path(video_path)
        if not self.python_exe.exists():
            raise FileNotFoundError(f"GenD venv python not found: {self.python_exe}")
        if not self.script_path.exists():
            raise FileNotFoundError(f"GenD score_single.py not found: {self.script_path}")

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [str(self.python_exe), str(self.script_path), str(resolved_video)],
                cwd=str(_BACKEND_DIR),
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            self.last_latency_s = round(time.perf_counter() - t0, 3)
            raise RuntimeError(
                f"GenD subprocess timed out after {self.timeout_s}s for {resolved_video}"
            ) from exc

        self.last_latency_s = round(time.perf_counter() - t0, 3)
        if proc.returncode != 0:
            err_tail = (proc.stderr or "").strip()[-800:]
            raise RuntimeError(
                f"GenD subprocess failed (rc={proc.returncode}) for {resolved_video}: {err_tail}"
            )

        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if not lines:
            err_tail = (proc.stderr or "").strip()[-400:]
            raise RuntimeError(
                f"GenD subprocess produced empty stdout for {resolved_video}. stderr: {err_tail}"
            )

        try:
            val = float(lines[-1])
        except ValueError as exc:
            raise RuntimeError(
                f"GenD subprocess stdout is not a float ({lines[-1]!r}) for {resolved_video}"
            ) from exc

        if not math.isfinite(val):
            raise RuntimeError(f"GenD returned non-finite score {val} for {resolved_video}")

        logger.info(
            f"[gend_client] {resolved_video.name} -> score={val:.6f} ({self.last_latency_s:.2f}s)"
        )
        return val
