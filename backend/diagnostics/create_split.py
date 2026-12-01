import csv
import random
from pathlib import Path
from collections import Counter, defaultdict

MANIFEST = Path("eval_data/manifest.csv")
OUT_CSV = Path("eval_data/split_assignment.csv")

with open(MANIFEST, "r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 154, f"Expected 154 rows in manifest, got {len(rows)}"

# Group SDFVD by pair index (1..53)
sdfvd_groups = defaultdict(list)
sf_groups = defaultdict(list)

for r in rows:
    p = Path(r["path"])
    if r["source"] == "sdfvd":
        stem = p.stem
        idx = stem[2:] if stem.startswith("vs") else stem[1:]
        sdfvd_groups[f"sdfvd_{idx}"].append(r)
    elif r["source"] == "synthforensics":
        sid = p.name.split("_")[0]
        sf_groups[f"sf_{sid}"].append(r)
    else:
        raise ValueError(f"Unknown source: {r['source']}")

assert len(sdfvd_groups) == 53
assert all(len(v) == 2 for v in sdfvd_groups.values())

rng = random.Random(42)

# SDFVD: 37 pairs (74 clips) -> tune, 16 pairs (32 clips) -> test
sdfvd_keys = sorted(sdfvd_groups.keys(), key=lambda k: int(k.split("_")[1]))
rng.shuffle(sdfvd_keys)
sdfvd_tune_keys = set(sdfvd_keys[:37])
sdfvd_test_keys = set(sdfvd_keys[37:])

# SynthForensics: 48 clips across 6 scene IDs (sizes: 15, 15, 8, 8, 1, 1).
# Target ~30% test = ~14-15 clips, keeping all 8 generators in both splits.
# Pick randomly between the two 15-clip scenes (012 and 019) for test -> 15 test (31.25%), 33 tune (68.75%).
sf_15 = ["sf_012", "sf_019"]
rng.shuffle(sf_15)
sf_test_keys = {sf_15[0]}
sf_tune_keys = set(sf_groups.keys()) - sf_test_keys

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

# Sort deterministically by split, source, class, filepath
assignments.sort(key=lambda x: (x["split"], x["source"], x["class"], x["filepath"]))

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["filepath", "class", "source", "split"])
    writer.writeheader()
    for a in assignments:
        writer.writerow({k: a[k] for k in ["filepath", "class", "source", "split"]})

print(f"Wrote {len(assignments)} rows to {OUT_CSV}")
counts = Counter((a["split"], a["class"], a["source"]) for a in assignments)
for k, c in sorted(counts.items()):
    print(f"  {k}: {c}")

# Verify zero group leakage
tune_groups = {a["_group"] for a in assignments if a["split"] == "tune"}
test_groups = {a["_group"] for a in assignments if a["split"] == "test"}
assert not (tune_groups & test_groups), "Group leakage detected!"
print("Group leakage check: PASSED (0 shared groups)")

# Check vs1.mp4 placement
for a in assignments:
    if Path(a["filepath"]).name == "vs1.mp4":
        print(f"vs1.mp4 assigned to: {a['split']} (group={a['_group']})")
