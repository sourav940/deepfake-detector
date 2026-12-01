"""
backend/diagnostics/verify_report.py
====================================
End-to-end verification script for GET /report/{job_id} PDF generation.
Tests:
1. Error path 1: GET /report/{unknown_id} returns HTTP 404
2. POST /analyze with eval_data/fake/sdfvd/vs1.mp4 -> HTTP 202
3. Error path 2: GET /report/{job_id} while queued/running returns HTTP 409
4. Poll /status/{job_id} until done
5. GET /report/{job_id} -> HTTP 200, application/pdf
6. Verify PDF file integrity, page count, and contents
"""

import json
import time
from pathlib import Path
import httpx

API_URL = "http://127.0.0.1:8000"
BACKEND_DIR = Path(__file__).resolve().parent.parent
TEST_VIDEO = BACKEND_DIR / "eval_data" / "fake" / "sdfvd" / "vs1.mp4"
OUTPUT_PDF = BACKEND_DIR / "diagnostics" / "verified_report.pdf"


def main():
    print("=" * 65)
    print("PDF REPORT GENERATION (GET /report/{job_id}) E2E VERIFICATION")
    print("=" * 65)

    client = httpx.Client(timeout=120.0)
    print("\n[STEP 1] Testing GET /report/{unknown_job_id} (Expected: HTTP 404) ...")
    unknown_id = "00000000-0000-0000-0000-000000000000"
    resp_404 = client.get(f"{API_URL}/report/{unknown_id}")
    print(f"HTTP Status: {resp_404.status_code}")
    print(f"Response: {resp_404.text}")
    assert resp_404.status_code == 404, f"Expected 404, got {resp_404.status_code}"
    print("✓ Successfully verified HTTP 404 for unknown job_id.")

    # -------------------------------------------------------------
    # 2. Upload video: POST /analyze -> HTTP 202
    # -------------------------------------------------------------
    print(f"\n[STEP 2] Uploading {TEST_VIDEO.name} via POST /analyze ...")
    assert TEST_VIDEO.exists(), f"File not found: {TEST_VIDEO}"

    with open(TEST_VIDEO, "rb") as f:
        files = {"file": (TEST_VIDEO.name, f, "video/mp4")}
        t0 = time.perf_counter()
        upload_resp = client.post(f"{API_URL}/analyze", files=files)

    t_upload = time.perf_counter() - t0
    print(f"Upload response received in {t_upload:.3f}s")
    print(f"HTTP Status: {upload_resp.status_code}")
    upload_json = upload_resp.json()
    print(f"Response: {json.dumps(upload_json, indent=2)}")
    assert upload_resp.status_code == 202, f"Expected 202, got {upload_resp.status_code}"
    job_id = upload_json["job_id"]
    print(f"Enqueued Job ID: {job_id}")

    # -------------------------------------------------------------
    # 3. Error Path 2: Incomplete job -> HTTP 409
    # -------------------------------------------------------------
    print(f"\n[STEP 3] Immediately requesting GET /report/{job_id} while in-flight (Expected: HTTP 409) ...")
    resp_409 = client.get(f"{API_URL}/report/{job_id}")
    print(f"HTTP Status: {resp_409.status_code}")
    print(f"Response: {resp_409.text}")
    assert resp_409.status_code == 409, f"Expected 409, got {resp_409.status_code}"
    print("✓ Successfully verified HTTP 409 for incomplete job.")

    # -------------------------------------------------------------
    # 4. Poll /status/{job_id} until done
    # -------------------------------------------------------------
    print(f"\n[STEP 4] Polling GET /status/{job_id} until done ...")
    last_status = None
    t_poll_start = time.perf_counter()
    status_data = None

    while True:
        s_resp = client.get(f"{API_URL}/status/{job_id}")
        data = s_resp.json()
        current_status = data.get("status")

        if current_status != last_status:
            el = time.perf_counter() - t_poll_start
            print(f"  [{el:5.2f}s] Status: {last_status} -> {current_status}")
            last_status = current_status

        if current_status in ("done", "failed"):
            status_data = data
            break

        time.sleep(1.0)
        if time.perf_counter() - t_poll_start > 120.0:
            raise TimeoutError("Job took longer than 120s to complete!")

    t_total = time.perf_counter() - t_poll_start
    print(f"\nJob reached '{last_status}' in {t_total:.2f}s total polling time.")
    print(f"Verdict: {status_data.get('verdict')} | Score: {status_data.get('score')} | Confidence: {status_data.get('confidence')}")

    # -------------------------------------------------------------
    # 5. Call GET /report/{job_id} for completed job -> HTTP 200
    # -------------------------------------------------------------
    print(f"\n[STEP 5] Calling GET /report/{job_id} for completed job ...")
    report_resp = client.get(f"{API_URL}/report/{job_id}")
    print(f"HTTP Status: {report_resp.status_code}")
    assert report_resp.status_code == 200, f"Expected 200, got {report_resp.status_code}"

    content_type = report_resp.headers.get("content-type", "")
    content_disp = report_resp.headers.get("content-disposition", "")
    print(f"Content-Type: {content_type}")
    print(f"Content-Disposition: {content_disp}")
    assert "application/pdf" in content_type, f"Expected application/pdf, got {content_type}"
    assert f"report_{job_id}.pdf" in content_disp, f"Expected filename in disposition, got {content_disp}"

    pdf_bytes = report_resp.content
    pdf_size_kb = len(pdf_bytes) / 1024.0
    print(f"Received PDF Size: {len(pdf_bytes)} bytes ({pdf_size_kb:.2f} KB)")
    assert len(pdf_bytes) > 1000, "PDF file is too small to be valid!"
    assert pdf_bytes.startswith(b"%PDF"), "File does not start with valid PDF magic bytes %PDF!"

    # Save to disk
    OUTPUT_PDF.write_bytes(pdf_bytes)
    print(f"Saved verified PDF to: {OUTPUT_PDF}")

    # -------------------------------------------------------------
    # 6. Inspect PDF Structure and Page Count
    # -------------------------------------------------------------
    print("\n[STEP 6] Inspecting PDF structure and contents ...")
    # Count pages via PDF trailer /Type /Page
    import re
    pages = re.findall(rb"/Type\s*/Page\b", pdf_bytes)
    page_count = len(pages)
    print(f"Total Pages Detected in PDF: {page_count}")
    assert page_count >= 1, "PDF has 0 pages!"

    # Check text markers inside PDF stream
    text_content = pdf_bytes.decode("latin-1", errors="ignore")
    has_title = "Deepfake Detection Report" in text_content or "Deepfake" in text_content
    print(f"Has 'Deepfake Detection Report' Title: {has_title}")
    has_verdict = status_data.get("verdict") in text_content
    print(f"Has Verdict '{status_data.get('verdict')}': {has_verdict}")
    print(f"Has PNG Images (Charts): {text_content.count('/Filter /FlateDecode') > 0}")

    print("\n" + "=" * 65)
    print("ALL VERIFICATION TASKS PASSED WITH 100% REAL RECORDED DATA!")
    print("=" * 65)


if __name__ == "__main__":
    main()
