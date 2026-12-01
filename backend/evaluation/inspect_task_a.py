import os, random
from collections import Counter
from core.video_loader import VideoLoader

loader = VideoLoader()
random.seed(42)

def sample_and_inspect(folder, name, n=8):
    files = [
        os.path.join(folder, f) for f in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, f)) and f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))
    ]
    sample = sorted(random.sample(files, min(n, len(files))))
    print(f"\n=== Sample from {name} ({len(files)} total) ===")
    for p in sample:
        meta = loader.get_metadata_only(p)
        w = meta.get("width")
        h = meta.get("height")
        fps = meta.get("fps", 0.0)
        dur = meta.get("duration_s", 0.0)
        codec = meta.get("codec")
        has_aud = meta.get("has_audio")
        print(f"  {os.path.basename(p):35s} | res={w}x{h} | fps={fps:.2f} | dur={dur:.2f}s | codec={codec} | audio={has_aud}")

sample_and_inspect('eval_data/fake/synthforensics', 'SynthForensics Fake', 8)
sample_and_inspect('eval_data/fake/sdfvd', 'SDFVD Fake', 8)
sample_and_inspect('eval_data/real/sdfvd', 'SDFVD Real', 8)

synth_files = [
    f for f in os.listdir('eval_data/fake/synthforensics')
    if os.path.isfile(os.path.join('eval_data/fake/synthforensics', f)) and f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))
]
gen_counts = Counter()
for f in synth_files:
    parts = os.path.splitext(f)[0].split('_')
    gen = parts[1] if len(parts) >= 3 else parts[0]
    gen_counts[gen] += 1

print("\n=== SynthForensics Generator Counts ===")
for gen, count in sorted(gen_counts.items()):
    print(f"  {gen:20s}: {count}")
