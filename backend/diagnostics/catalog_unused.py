import csv
import hashlib
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger
logger.remove()
logger.add(sys.stderr, level="WARNING")

from core.video_loader import VideoLoader
from evaluation.build_manifest import parse_generator_and_mode

def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

manifest_path = Path("eval_data/manifest.csv")
with open(manifest_path, "r", encoding="utf-8") as f:
    manifest_rows = list(csv.DictReader(f))

manifest_paths = {str(Path(r["path"])) for r in manifest_rows}
manifest_hashes = {}
for r in manifest_rows:
    p = Path(r["path"])
    manifest_hashes[file_sha256(p)] = str(p)

loader = VideoLoader()

# Task 1: Check all .mp4 in eval_data/fake/synthforensics/ (top-level) not in manifest.csv
sf_dir = Path("eval_data/fake/synthforensics")
all_sf = sorted([p for p in sf_dir.glob("*.mp4")])
unused_sf = [p for p in all_sf if str(p) not in manifest_paths]

print(f"=== TASK 1: eval_data/fake/synthforensics/ ===")
print(f"Total top-level .mp4: {len(all_sf)} | In manifest: {len(all_sf) - len(unused_sf)} | Unused: {len(unused_sf)}")

valid_new = []
dup_new = []
err_new = []
seen_new_hashes = {}

for p in unused_sf:
    h = file_sha256(p)
    if h in manifest_hashes:
        dup_new.append((str(p), f"exact_dup_of_manifest:{manifest_hashes[h]}"))
        continue
    if h in seen_new_hashes:
        dup_new.append((str(p), f"exact_dup_of_unused:{seen_new_hashes[h]}"))
        continue
    seen_new_hashes[h] = str(p)

    # Full load through VideoLoader
    vd = loader.load(str(p))
    if vd.error:
        err_new.append((str(p), vd.error))
        continue
    gen, mode = parse_generator_and_mode(p.name)
    sid = p.name.split("_")[0]
    dur = vd.analyzed_duration or vd.duration_seconds
    valid_new.append({
        "path": str(p),
        "label": "fake",
        "source": "synthforensics",
        "generator": gen,
        "mode": mode,
        "scene_id": sid,
        "duration_s": round(float(dur), 3),
        "width": int(vd.width),
        "height": int(vd.height),
        "fps": round(float(vd.fps), 3),
        "has_audio": bool(vd.has_audio),
        "sampled": len(vd.frames),
        "temporal": len(vd.temporal_frames),
    })

print(f"Validated usable: {len(valid_new)} | Duplicates: {len(dup_new)} | Corrupt/Load errors: {len(err_new)}")
if dup_new:
    print("  Duplicates:", dup_new)
if err_new:
    print("  Errors:", err_new)

# Scene and generator distributions: existing 48 vs newly validated
orig_sf = [r for r in manifest_rows if r["source"] == "synthforensics"]
print("\nOrig 48 SF scene distribution:", dict(sorted(Counter(Path(r["path"]).name.split("_")[0] for r in orig_sf).items(), key=lambda x: -x[1])))
print("New valid SF scene distribution:", dict(sorted(Counter(x["scene_id"] for x in valid_new).items(), key=lambda x: -x[1])))
print("Combined SF scene distribution:", dict(sorted(Counter([Path(r["path"]).name.split("_")[0] for r in orig_sf] + [x["scene_id"] for x in valid_new]).items(), key=lambda x: -x[1])))

print("\nOrig 48 SF generator distribution:", dict(sorted(Counter(r["generator"] for r in orig_sf).items())))
print("New valid SF generator distribution:", dict(sorted(Counter(x["generator"] for x in valid_new).items())))
print("Combined SF generator distribution:", dict(sorted(Counter([r["generator"] for r in orig_sf] + [x["generator"] for x in valid_new]).items())))

# Task 2: Check eval_data/_downloads/ and eval_data/fake/synthforensics/I2V/...
print("\n=== TASK 2: _downloads and I2V subdirectory ===")
extra_dirs = [Path("eval_data/_downloads"), Path("eval_data/fake/synthforensics/I2V")]
all_known_hashes = dict(manifest_hashes)
all_known_hashes.update(seen_new_hashes)

for ed in extra_dirs:
    files = sorted(list(ed.rglob("*")))
    mp4s = [f for f in files if f.is_file() and f.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}]
    other_files = [f for f in files if f.is_file() and f.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}]
    print(f"Dir {ed}: {len(mp4s)} videos, {len(other_files)} non-video files")
    if other_files:
        print(f"  Non-video sample: {[str(x) for x in other_files[:10]]}")
    dup_cnt = 0
    distinct = []
    for f in mp4s:
        h = file_sha256(f)
        if h in all_known_hashes:
            dup_cnt += 1
        else:
            distinct.append(str(f))
            all_known_hashes[h] = str(f)
    print(f"  Exact hash matches with manifest/unused: {dup_cnt}/{len(mp4s)} | Distinct new videos: {len(distinct)}")
    if distinct:
        print("  Distinct sample:", distinct[:10])

import json
with open("diagnostics/validated_new_sf.json", "w", encoding="utf-8") as f:
    json.dump(valid_new, f, indent=2)
print(f"\nSaved {len(valid_new)} validated entries to diagnostics/validated_new_sf.json")
