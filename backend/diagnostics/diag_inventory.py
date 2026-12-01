import csv
from pathlib import Path
from collections import Counter

with open("eval_data/manifest.csv", "r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

sdfvd_r = {Path(r["path"]).stem[1:]: r for r in rows if r["source"] == "sdfvd" and r["label"] == "real"}
sdfvd_f = {Path(r["path"]).stem[2:]: r for r in rows if r["source"] == "sdfvd" and r["label"] == "fake"}
overlap = sorted(set(sdfvd_r) & set(sdfvd_f), key=int)
print(f"SDFVD real: {len(sdfvd_r)}, fake: {len(sdfvd_f)}, paired overlap: {len(overlap)}")

same_dims = 0
for k in overlap:
    rr, rf = sdfvd_r[k], sdfvd_f[k]
    if rr["width"] == rf["width"] and rr["height"] == rf["height"] and abs(float(rr["duration_s"]) - float(rf["duration_s"])) < 0.2:
        same_dims += 1
    if int(k) <= 10:
        print(f"  pair {k}: real=({rr['width']}x{rr['height']}, {rr['duration_s']}s) | fake=({rf['width']}x{rf['height']}, {rf['duration_s']}s)")
print(f"Pairs with matching dims & duration: {same_dims}/{len(overlap)}")

sf = [r for r in rows if r["source"] == "synthforensics"]
sf_ids = Counter(Path(r["path"]).name.split("_")[0] for r in sf)
print("SynthForensics scene IDs:", dict(sorted(sf_ids.items(), key=lambda x: -x[1])))
sf_gens = Counter(r["generator"] for r in sf)
print("SynthForensics generators:", dict(sorted(sf_gens.items())))
