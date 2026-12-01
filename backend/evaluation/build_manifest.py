import argparse
import csv
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from core.video_loader import VideoLoader

def parse_args():
    parser = argparse.ArgumentParser(description="Build evaluation manifest")
    parser.add_argument("--max-per-generator", type=int, default=6,
                        help="Max videos per generator for SynthForensics (default 6)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for selection and manifest shuffle (default 42)")
    parser.add_argument("--data-dir", type=str, default="eval_data",
                        help="Root directory for datasets (default eval_data)")
    parser.add_argument("--out", type=str, default="eval_data/manifest.csv",
                        help="Output manifest CSV path (default eval_data/manifest.csv)")
    return parser.parse_args()

def parse_generator_and_mode(filename: str) -> tuple[str, str]:
    # e.g. 000_cogvideox_i2v.mp4 -> generator='cogvideox', mode='i2v'
    # e.g. 000_daVinci-MagiHuman_t2v.mp4 -> generator='daVinci-MagiHuman', mode='t2v'
    # e.g. 000_ltx_2-3_i2v.mp4 -> generator='ltx_2-3', mode='i2v'
    name = os.path.splitext(filename)[0]
    parts = name.split('_')
    mode = parts[-1].lower() if len(parts) >= 3 else "unknown"
    gen = '_'.join(parts[1:-1]) if len(parts) >= 3 else parts[0]
    return gen, mode

def build_manifest():
    args = parse_args()
    loader = VideoLoader()
    base_dir = Path(args.data_dir)
    
    excluded_files = []
    
    # 1. Discover all candidate video files
    # Structure: eval_data/{real,fake}/{own,sdfvd,synthforensics}
    candidates = [] # list of (path, label, source, generator, mode)
    
    for label in ["real", "fake"]:
        label_dir = base_dir / label
        if not label_dir.exists():
            continue
        for source_dir in label_dir.iterdir():
            if not source_dir.is_dir() or source_dir.name.startswith("."):
                continue
            source = source_dir.name
            for file_path in source_dir.glob("*"):
                if not file_path.is_file() or not file_path.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]:
                    continue
                
                if source == "synthforensics":
                    gen, mode = parse_generator_and_mode(file_path.name)
                elif source == "sdfvd":
                    gen = "original" if label == "real" else "remaker_ai"
                    mode = "none"
                elif source == "own":
                    gen = "camera"
                    mode = "none"
                else:
                    gen = "unknown"
                    mode = "none"
                
                candidates.append((str(file_path), label, source, gen, mode))
                
    print(f"Total candidate video files discovered: {len(candidates)}")
    
    # 2. Inspect metadata and filter
    valid_entries = []
    for path, label, source, gen, mode in candidates:
        meta = loader.get_metadata_only(path)
        if meta.get("error"):
            excluded_files.append((path, f"loader_error: {meta['error']}"))
            continue
        if not meta.get("has_video", False):
            excluded_files.append((path, "no_video_stream"))
            continue
        dur = meta.get("duration_s", 0.0)
        if dur > 40.0:
            excluded_files.append((path, f"duration_too_long: {dur:.2f}s > 40s"))
            continue
        
        valid_entries.append({
            "path": path,
            "label": label,
            "source": source,
            "generator": gen,
            "mode": mode,
            "duration_s": round(dur, 3),
            "width": meta.get("width", 0),
            "height": meta.get("height", 0),
            "fps": round(meta.get("fps", 0.0), 3),
            "has_audio": bool(meta.get("has_audio", False)),
        })
        
    print(f"Valid video files (<= 40s with video stream): {len(valid_entries)}")
    if excluded_files:
        print(f"Excluded files ({len(excluded_files)}):")
        for p, reason in excluded_files:
            print(f"  {os.path.basename(p)}: {reason}")
    else:
        print("Excluded files: None")

    # 3. Apply capping for SynthForensics (--max-per-generator)
    # Balanced between i2v and t2v if both exist
    synth_by_gen = defaultdict(lambda: {"i2v": [], "t2v": [], "other": []})
    non_synth = []
    
    for entry in valid_entries:
        if entry["source"] == "synthforensics":
            gen = entry["generator"]
            mode = entry["mode"]
            if mode in synth_by_gen[gen]:
                synth_by_gen[gen][mode].append(entry)
            else:
                synth_by_gen[gen]["other"].append(entry)
        else:
            non_synth.append(entry)
            
    selected_synth = []
    for gen, mode_dict in sorted(synth_by_gen.items()):
        i2v_list = sorted(mode_dict["i2v"], key=lambda x: x["path"])
        t2v_list = sorted(mode_dict["t2v"], key=lambda x: x["path"])
        other_list = sorted(mode_dict["other"], key=lambda x: x["path"])
        
        rng = random.Random(args.seed)
        rng.shuffle(i2v_list)
        rng.shuffle(t2v_list)
        rng.shuffle(other_list)
        
        max_k = args.max_per_generator
        if i2v_list and t2v_list:
            half = max_k // 2
            pick_i2v = i2v_list[:half]
            pick_t2v = t2v_list[: (max_k - len(pick_i2v))]
            chosen = pick_i2v + pick_t2v
        elif t2v_list:
            chosen = t2v_list[:max_k]
        elif i2v_list:
            chosen = i2v_list[:max_k]
        else:
            chosen = other_list[:max_k]
            
        selected_synth.extend(chosen)
        
    manifest_entries = non_synth + selected_synth
    
    # 4. Seed-shuffle the entire manifest so a partial run has a representative mix
    rng = random.Random(args.seed)
    rng.shuffle(manifest_entries)
    
    # 5. Write to CSV
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    fieldnames = [
        "path", "label", "source", "generator",
        "duration_s", "width", "height", "fps", "has_audio"
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for e in manifest_entries:
            writer.writerow(e)
            
    print(f"\nManifest successfully written to: {out_path.resolve()}")
    print(f"Total entries in manifest: {len(manifest_entries)}")
    
    # Summary counts
    print("\n=== Counts by Label x Source ===")
    label_source_counts = Counter((e["label"], e["source"]) for e in manifest_entries)
    for (lbl, src), cnt in sorted(label_source_counts.items()):
        print(f"  {lbl:6s} | {src:16s}: {cnt}")
        
    print("\n=== Counts by Generator ===")
    gen_counts = Counter(e["generator"] for e in manifest_entries)
    for gen, cnt in sorted(gen_counts.items()):
        print(f"  {gen:20s}: {cnt}")

if __name__ == "__main__":
    build_manifest()
