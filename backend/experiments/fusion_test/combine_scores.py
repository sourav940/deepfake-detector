"""Combine precomputed GenD (face-cropped) and GenConViT scores without re-running models.

Pure pandas score-level fusion analysis across two simple non-trained rules:
  - fused_score_avg = mean(gend_score, genconvit_score)
  - fused_score_max = max(gend_score, genconvit_score)
using a 0.5 threshold ('fake' if score >= 0.5 else 'real').
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

VERDICT_COLS = [
    "gend_verdict",
    "genconvit_verdict",
    "fused_verdict_avg",
    "fused_verdict_max",
]

GROUPS: List[Tuple[str, str, Optional[str]]] = [
    ("real", "real", None),
    ("sdfvd-fake", "fake", "sdfvd"),
    ("synthforensics-fake", "fake", "synthforensics"),
]


def resolve_input_path(path: Path) -> Path:
    """Resolve input CSV relative to CWD or backend/."""
    if path.exists():
        return path
    backend_root = Path(__file__).resolve().parents[2]
    candidate = backend_root / path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"CSV file not found: {path}")


def resolve_output_path(path: Path) -> Path:
    """Resolve relative output paths under backend/ when run from repo root."""
    if path.is_absolute():
        return path
    backend_root = Path(__file__).resolve().parents[2]
    if Path.cwd() == backend_root or not (backend_root.exists() and (Path.cwd() / "backend").exists()):
        return path
    return backend_root / path


def verdict_from_score(score: float, threshold: float = 0.5) -> str:
    if pd.isna(score):
        return "no_face_detected"
    return "fake" if float(score) >= threshold else "real"


def merge_score_csvs(gend_csv: Path, genconvit_csv: Path) -> pd.DataFrame:
    """Load both result CSVs, warn on any path mismatches, and inner-join on 'path'."""
    gend_df = pd.read_csv(gend_csv)
    gc_df = pd.read_csv(genconvit_csv)

    gend_paths = set(gend_df["path"].astype(str))
    gc_paths = set(gc_df["path"].astype(str))

    only_gend = sorted(gend_paths - gc_paths)
    only_gc = sorted(gc_paths - gend_paths)
    if only_gend or only_gc:
        print("[WARN] Path mismatch detected between input CSVs (inner join will exclude unmatched rows):")
        if only_gend:
            print(f"  Only in GenD CSV ({len(only_gend)}): {only_gend}")
        if only_gc:
            print(f"  Only in GenConViT CSV ({len(only_gc)}): {only_gc}")

    # Keep shared metadata once while preserving all GenD + GenConViT columns.
    gc_extra_cols = [c for c in gc_df.columns if c not in {"source", "generator", "true_label"}]
    merged = pd.merge(gend_df, gc_df[gc_extra_cols], on="path", how="inner")

    merged["true_label"] = merged["true_label"].astype(str).str.strip().str.lower()
    merged["source"] = merged["source"].fillna("").astype(str).str.strip().str.lower()

    gend_scores = pd.to_numeric(merged["gend_score"], errors="coerce")
    gc_scores = pd.to_numeric(merged["genconvit_score"], errors="coerce")
    score_pair = pd.concat([gend_scores, gc_scores], axis=1)

    merged["fused_score_avg"] = score_pair.mean(axis=1, skipna=True).round(6)
    merged["fused_score_max"] = score_pair.max(axis=1, skipna=True).round(6)
    merged["fused_verdict_avg"] = merged["fused_score_avg"].apply(verdict_from_score)
    merged["fused_verdict_max"] = merged["fused_score_max"].apply(verdict_from_score)

    return merged


def _accuracy_cell(sub: pd.DataFrame, col: str) -> str:
    total = len(sub)
    if total == 0:
        return "0/0 (N/A)"
    correct = int((sub[col].astype(str).str.lower() == sub["true_label"]).sum())
    return f"{correct}/{total} ({correct / total * 100.0:.1f}%)"


def print_comparison_report(merged: pd.DataFrame) -> None:
    """Print per-group tables, side-by-side accuracy comparison, and overall accuracy."""
    per_video_cols = [
        "path",
        "generator",
        "true_label",
        "gend_score",
        "genconvit_score",
        "fused_score_avg",
        "fused_score_max",
        "gend_verdict",
        "genconvit_verdict",
        "fused_verdict_avg",
        "fused_verdict_max",
    ]

    summary_rows = []
    for group_name, target_label, target_source in GROUPS:
        mask = merged["true_label"] == target_label
        if target_source is not None:
            mask = mask & (merged["source"] == target_source)
        sub = merged[mask]

        print(f"\n=== Group: {group_name} (n={len(sub)}) ===")
        if sub.empty:
            print("(no matching rows)")
        else:
            print(sub[per_video_cols].to_string(index=False))

        metric = "specificity (real)" if group_name == "real" else "accuracy"
        row = {"group": group_name, "metric": metric, "n": len(sub)}
        for col in VERDICT_COLS:
            row[col] = _accuracy_cell(sub, col)
        summary_rows.append(row)

    print("\n=== Per-Group Side-by-Side Comparison ===")
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))

    print(f"\n=== Overall Accuracy Across All Videos (n={len(merged)}) ===")
    overall_accs = {}
    for col in VERDICT_COLS:
        correct = int((merged[col].astype(str).str.lower() == merged["true_label"]).sum())
        acc = (correct / len(merged) * 100.0) if len(merged) else 0.0
        overall_accs[col] = acc
        print(f"  {col:<20}: {correct}/{len(merged)} ({acc:.1f}%)")

    best_single = max(overall_accs["gend_verdict"], overall_accs["genconvit_verdict"])
    for fuse_col in ("fused_verdict_avg", "fused_verdict_max"):
        fuse_acc = overall_accs[fuse_col]
        if fuse_acc > best_single:
            status = f"BEATS both individual models (+{fuse_acc - best_single:.1f} pp over best single)"
        elif fuse_acc == best_single:
            status = "TIES best single model"
        else:
            status = f"BELOW best single model ({fuse_acc - best_single:.1f} pp vs best single)"
        print(f"  -> {fuse_col}: {status}")

    print(
        "\n[Note] Sample size n={} is too small to fit a proper logistic-regression combiner "
        "(that belongs in the full 102-video held-out test later); this script only evaluates "
        "simple, non-trained fusion rules (average, max).".format(len(merged))
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combine precomputed GenD and GenConViT scores using average and max fusion."
    )
    parser.add_argument(
        "--gend_csv",
        type=Path,
        default=Path("experiments/gend_test/gend_facecrop_results.csv"),
        help="Path to GenD face-cropped results CSV.",
    )
    parser.add_argument(
        "--genconvit_csv",
        type=Path,
        default=Path("experiments/genconvit_test/genconvit_results.csv"),
        help="Path to GenConViT results CSV.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/fusion_test/fusion_results.csv"),
        help="Output CSV path for merged + fused results.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gend_csv = resolve_input_path(args.gend_csv)
    genconvit_csv = resolve_input_path(args.genconvit_csv)
    out_path = resolve_output_path(args.out)

    merged = merge_score_csvs(gend_csv, genconvit_csv)
    print_comparison_report(merged)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)
    print(f"\nSaved merged fusion CSV to: {out_path}")


if __name__ == "__main__":
    main()
