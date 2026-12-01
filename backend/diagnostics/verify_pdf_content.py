import re
import zlib
from pathlib import Path

pdf_path = Path(r"C:\Users\HP\Documents\deepfake-detector\backend\diagnostics\verified_report.pdf")
raw = pdf_path.read_bytes()

print(f"File size: {len(raw)} bytes")
print("Starts with %PDF:", raw.startswith(b"%PDF"))

# Find all streams using regex that handles binary streams
pattern = re.compile(rb"stream[\r\n]+(.*?)[\r\n]+endstream", re.DOTALL)
count = 0
for match in pattern.finditer(raw):
    count += 1
    stream_data = match.group(1)
    try:
        decompressed = zlib.decompress(stream_data)
        # Look for text strings in parentheses
        texts = re.findall(rb"\((.*?)\)", decompressed)
        if texts:
            decoded = " ".join(t.decode("latin1", errors="ignore") for t in texts if len(t) > 1)
            if any(k in decoded for k in ["Deepfake", "REAL", "Agent", "Timeline", "Visual", "Temporal", "Frequency"]):
                print(f"\n[STREAM {count}] Found Content:")
                print(decoded[:300])
    except Exception:
        # Image stream or failed decompression
        pass
