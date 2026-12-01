import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

# Back up manifest.csv and split_assignment.csv first
shutil.copy2("eval_data/manifest.csv", "eval_data/manifest_154.bak.csv")
shutil.copy2("eval_data/split_assignment.csv", "eval_data/split_assignment_154.bak.csv")
print("Backed up manifest.csv -> manifest_154.bak.csv and split_assignment.csv -> split_assignment_154.bak.csv")

# Task 3: Update manifest.csv with the 102 newly validated SynthForensics clips
with open("eval_data/manifest_154.bak.csv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    orig_rows = list(reader)

with open("diagnostics/validated_new_sf.json", "r", encoding="utf-8") as f:
    new_sf = json.load(f)

existing_paths = {str(Path(r["path"])) for r in orig_rows}
added = 0
all_rows = list(orig_rows)
for item in new_sf:
    p_str = str(Path(item["path"]))
    if p_str not in existing_paths:
        all_rows.append({
            "path": p_str,
            "label": item["label"],
            "source": item["source"],
            "generator": item["generator"],
            "duration_s": item["duration_s"],
            "width": item["width"],
            "height": item["height"],
            "fps": item["fps"],
            "has_audio": item["has_audio"],
        })
        existing_paths.add(p_str)
        added += 1

assert len(all_rows) == 256, f"Expected 256 rows, got {len(all_rows)}"
with open("eval_data/manifest.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(all_rows)

print(f"\nUpdated eval_data/manifest.csv: {len(orig_rows)} + {added} = {len(all_rows)} rows")
print("New manifest by (label, source):", dict(sorted(Counter((r["label"], r["source"]) for r in all_rows).items())))
print("New manifest by generator:", dict(sorted(Counter(r["generator"] for r in all_rows).items())))

# Task 4: Rebuild stratified grouped tune/test split (blind to all model scores)
# Target: 154 tune (32 SDFVD pairs = 64 + 6 SF scenes = 90) / 102 test (21 SDFVD pairs = 42 + 4 SF scenes = 60)
sdfvd_groups = defaultdict(list)
sf_groups = defaultdict(list)

for r in all_rows:
    p = Path(r["path"])
    if r["source"] == "sdfvd":
        stem = p.stem
        idx = stem[2:] if stem.startswith("vs") else stem[1:]
        sdfvd_groups[f"sdfvd_{idx}"].append(r)
    else:
        sid = p.name.split("_")[0]
        sf_groups[f"sf_{sid}"].append(r)

assert len(sdfvd_groups) == 53 and all(len(v) == 2 for v in sdfvd_groups.values())
assert len(sf_groups) == 10 and all(len(v) == 15 for v in sf_groups.values())

rng = random.Random(42)

sdfvd_keys = sorted(sdfvd_groups.keys(), key=lambda k: int(k.split("_")[1]))
rng.shuffle(sdfvd_keys)
sdfvd_tune_keys = set(sdfvd_keys[:32])
sdfvd_test_keys = set(sdfvd_keys[32:])

sf_keys = sorted(sf_groups.keys())
rng.shuffle(sf_keys)
sf_tune_keys = set(sf_keys[:6])
sf_test_keys = set(sf_keys[6:])

assignments = []
for k, items in sdfvd_groups.items():
    sp = "tune" if k in sdfvd_tune_keys else "test"
    for r in items:
        assignments.append({
            "filepath": r["path"],
            "class": r["label"],
            "source": r["source"],
            "split": sp,
            "_group": k,
        })

for k, items in sf_groups.items():
    sp = "tune" if k in sf_tune_keys else "test"
    for r in items:
        assignments.append({
            "filepath": r["path"],
            "class": r["label"],
            "source": r["source"],
            "split": sp,
            "_group": k,
        })

assignments.sort(key=lambda x: (x["split"], x["source"], x["class"], x["filepath"]))

with open("eval_data/split_assignment.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["filepath", "class", "source", "split"])
    writer.writeheader()
    for a in assignments:
        writer.writerow({k: a[k] for k in ["filepath", "class", "source", "split"]})

print(f"\nWrote {len(assignments)} rows to eval_data/split_assignment.csv")
print("Split counts:", dict(sorted(Counter((a["split"], a["class"], a["source"]) for a in assignments).items())))
tune_groups = {a["_group"] for a in assignments if a["split"] == "tune"}
test_groups = {a["_group"] for a in assignments if a["split"] == "test"}
assert not (tune_groups & test_groups), "Group leakage!"
print(f"Tune groups: {len(tune_groups)} ({sorted(g for g in tune_groups if g.startswith('sf_'))})")
print(f"Test groups: {len(test_groups)} ({sorted(g for g in test_groups if g.startswith('sf_'))})")
print("Group leakage check: PASSED (0 shared groups)")
