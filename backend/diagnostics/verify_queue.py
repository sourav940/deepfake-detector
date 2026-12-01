"""
backend/diagnostics/verify_queue.py
===================================
End-to-end verification script for Celery + Redis async queue implementation.
Tests:
1. Docker Redis ping & /health endpoint
2. POST /analyze (HTTP 202) + polling /status/{job_id} until done
3. Validating uploads/ folder cleanliness after completion
4. Failure path 1: Unsupported file extension (.txt) returns HTTP 400 with ERROR schema
5. Failure path 2: Redis failure returns HTTP 503 with ERROR schema and leaves no file in uploads/
"""

import json
import os
import subprocess
import time
from pathlib import Path
import httpx

BACKEND_DIR = Path(__file__).resolve().parent.parent
API_URL = "http://127.0.0.1:8000"
TEST_VIDEO = BACKEND_DIR / "eval_data" / "fake" / "sdfvd" / "vs1.mp4"
UPLOADS_DIR = BACKEND_DIR / "uploads"


def log(section: str, msg: str):
    print(f"\n[{section}] {msg}")


def main():
    print("=" * 60)
    print("CELERY + REDIS ASYNC JOB QUEUE E2E VERIFICATION")
    print("=" * 60)

    client = httpx.Client(timeout=120.0)

    # ---------------------------------------------------------
    # 1. Check Redis & /health
    # ---------------------------------------------------------
    log("TASK 8", "Testing Docker Redis ping...")
    res = subprocess.run(
        ["docker", "exec", "redis", "redis-cli", "ping"],
        capture_output=True,
        text=True,
    )
    redis_ping = res.stdout.strip()
    print(f"docker exec redis redis-cli ping -> {redis_ping}")
    assert redis_ping == "PONG", f"Expected PONG, got {redis_ping}"

    log("HEALTH", "Checking GET /health ...")
    health_resp = client.get(f"{API_URL}/health")
    print(f"Status Code: {health_resp.status_code}")
    print(f"Body: {json.dumps(health_resp.json(), indent=2)}")
    assert health_resp.status_code == 200
    assert health_resp.json()["redis_connected"] is True

    # ---------------------------------------------------------
    # 2. Upload video (Task 11)
    # ---------------------------------------------------------
    log("TASK 11", f"Uploading test video: {TEST_VIDEO.name} ...")
    assert TEST_VIDEO.exists(), f"Video file not found: {TEST_VIDEO}"

    uploads_before = list(UPLOADS_DIR.glob("*"))
    print(f"Files in uploads/ before: {[f.name for f in uploads_before]}")

    with open(TEST_VIDEO, "rb") as f:
        files = {"file": (TEST_VIDEO.name, f, "video/mp4")}
        t_upload_start = time.perf_counter()
        resp = client.post(f"{API_URL}/analyze", files=files)

    t_upload_duration = time.perf_counter() - t_upload_start
    print(f"POST /analyze response time: {t_upload_duration:.3f}s (non-blocking!)")
    print(f"HTTP Status: {resp.status_code}")
    post_json = resp.json()
    print(f"Response: {json.dumps(post_json, indent=2)}")
    assert resp.status_code == 202, f"Expected 202, got {resp.status_code}"
    job_id = post_json["job_id"]
    assert post_json["status"] == "queued"

    # Poll /status/{job_id} until done
    log("TASK 11", f"Polling GET /status/{job_id} ...")
    last_status = None
    transitions = []
    final_data = None
    poll_start = time.perf_counter()

    while True:
        status_resp = client.get(f"{API_URL}/status/{job_id}")
        data = status_resp.json()
        current_status = data.get("status")

        if current_status != last_status:
            elapsed = time.perf_counter() - poll_start
            transitions.append((elapsed, current_status))
            print(f"  [{elapsed:6.2f}s] Status transition: {last_status} -> {current_status}")
            last_status = current_status

        if current_status in ("done", "failed"):
            final_data = data
            break

        time.sleep(1.0)
        if time.perf_counter() - poll_start > 120.0:
            raise TimeoutError("Polling exceeded 120 seconds!")

    total_poll_time = time.perf_counter() - poll_start
    print(f"\nJob completed in {total_poll_time:.2f}s total polling time.")
    print("Status transitions observed:")
    for el, st in transitions:
        print(f"  - at {el:.2f}s: {st}")

    print("\nFINAL PIPELINE JSON RESULT:")
    print(json.dumps(final_data, indent=2))
    assert final_data["status"] == "done"
    assert final_data["verdict"] in ("REAL", "FAKE", "SUSPICIOUS")
    assert "agent_scores" in final_data
    assert "timeline_scores" in final_data

    # Check uploads/ is empty after successful job
    uploads_after = list(UPLOADS_DIR.glob("*"))
    print(f"\nFiles in uploads/ after successful job: {[f.name for f in uploads_after]}")
    assert len(uploads_after) == 0, f"Expected empty uploads/, found: {uploads_after}"

    # ---------------------------------------------------------
    # 3. Task 12 — Failure Path 1: Unsupported File (.txt)
    # ---------------------------------------------------------
    log("TASK 12", "Testing unsupported file (.txt) rejection ...")
    dummy_txt = BACKEND_DIR / "diagnostics" / "test_unsupported.txt"
    dummy_txt.write_text("This is an invalid file for deepfake detector", encoding="utf-8")

    with open(dummy_txt, "rb") as f:
        files = {"file": ("test_unsupported.txt", f, "text/plain")}
        resp_txt = client.post(f"{API_URL}/analyze", files=files)

    print(f"HTTP Status: {resp_txt.status_code}")
    txt_json = resp_txt.json()
    print(f"Response: {json.dumps(txt_json, indent=2)}")
    assert resp_txt.status_code == 400
    assert txt_json["verdict"] == "ERROR"
    assert txt_json["error_stage"] == "validate"

    # ---------------------------------------------------------
    # 4. Task 12 — Failure Path 2: Redis Failure (HTTP 503 & Cleanup)
    # ---------------------------------------------------------
    log("TASK 12", "Testing Redis failure path: stopping Redis container ...")
    subprocess.run(["docker", "stop", "redis"], check=True)
    print("Redis container stopped.")

    try:
        # Check /health shows unreachable
        health_stopped = client.get(f"{API_URL}/health").json()
        print(f"Health when Redis stopped: {health_stopped}")
        assert health_stopped["redis_connected"] is False

        # Attempt upload with Redis down
        with open(TEST_VIDEO, "rb") as f:
            files = {"file": (TEST_VIDEO.name, f, "video/mp4")}
            resp_503 = client.post(f"{API_URL}/analyze", files=files)

        print(f"HTTP Status: {resp_503.status_code}")
        err_503_json = resp_503.json()
        print(f"Response: {json.dumps(err_503_json, indent=2)}")
        assert resp_503.status_code == 503
        assert err_503_json["verdict"] == "ERROR"
        assert err_503_json["error_stage"] == "enqueue"

        # Check uploads/ has NO lingering file
        uploads_during_failure = list(UPLOADS_DIR.glob("*"))
        print(f"Files in uploads/ after 503 failure: {[f.name for f in uploads_during_failure]}")
        assert len(uploads_during_failure) == 0, f"Lingering file found in uploads/: {uploads_during_failure}"

    finally:
        # Always restart Redis
        log("CLEANUP", "Restarting Redis container ...")
        subprocess.run(["docker", "start", "redis"], check=True)
        # Wait a moment for Redis to accept connections
        time.sleep(2.0)
        res_ping = subprocess.run(
            ["docker", "exec", "redis", "redis-cli", "ping"],
            capture_output=True,
            text=True,
        )
        print(f"Redis restarted -> {res_ping.stdout.strip()}")

    print("\n" + "=" * 60)
    print("ALL VERIFICATION TASKS COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
