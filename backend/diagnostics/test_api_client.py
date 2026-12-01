import json
import os
import requests
import time

BASE_URL = "http://127.0.0.1:8000"

print("--- Testing GET /health ---")
r_health = requests.get(f"{BASE_URL}/health", timeout=10)
print(f"Status: {r_health.status_code}")
print(f"Body: {r_health.json()}")

test_video = "eval_data/fake/sdfvd/vs1.mp4"
assert os.path.exists(test_video), f"Test video not found: {test_video}"

print(f"\n--- Testing POST /analyze with {test_video} ---")
t0 = time.time()
with open(test_video, "rb") as f:
    files = {"file": ("vs1.mp4", f, "video/mp4")}
    r_analyze = requests.post(f"{BASE_URL}/analyze", files=files, timeout=120)

elapsed = time.time() - t0
print(f"Status: {r_analyze.status_code} ({elapsed:.2f}s)")
data = r_analyze.json()
print("\nActual JSON Response:")
print(json.dumps(data, indent=2))

# Verify uploads dir has no leftover files
upload_dir = "uploads"
if os.path.exists(upload_dir):
    files_left = os.listdir(upload_dir)
    print(f"\nFiles remaining in {upload_dir}/: {files_left}")
    assert len(files_left) == 0, f"Expected empty uploads dir, found: {files_left}"
    print("Temporary upload file cleanly deleted from disk!")
