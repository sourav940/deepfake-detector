"""Full 102-video score fusion and ROC-AUC benchmark against production baseline.

Combines precomputed `gend_full_results.csv` and `genconvit_full_results.csv`
on 'path', computes simple non-trained fusion rules (average and max), and
evaluates ROC-AUC (`sklearn.metrics.roc_auc_score`) and 0.5-threshold accuracy
overall, by source (sdfvd vs synthforensics), by generator, and against the
current production baseline:
  - Production Overall Fused ROC-AUC : 0.6549
  - Production SDFVD-clean ROC-AUC   : 0.6281
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
from sklearn.metrics import roc_auc_score

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from combine_scores import (  # noqa: E402
    merge_score_csvs,
    resolve_input_path,
    resolve_output_path,
    verdict_from_score,
)

PROD_OVERALL_AUC = 0.6549
PROD_SDFVD_CLEAN_AUC = 0.6281

METHODS: Tuple[Tuple[str, str], ...] = (
    ("GenD", "gend_score"),
    ("GenConViT", "genconvit_score"),
    ("Fused-Avg", "fused_score_avg"),
    ("Fused-Max", "fused_score_max"),
)


def _compute_acc(df: pd.DataFrame, score_col: str) -> Tuple[int, int, float]:
    """Compute 0.5-threshold accuracy across all rows in `df`."""
    total = len(df)
    if total == 0:
        return 0, 0, float("nan")
    scores = pd.to_numeric(df[score_col], errors="coerce")
    preds = scores.apply(verdict_from_score)
    correct = int((preds == df["true_label"]).sum())
    return correct, total, (correct / total * 100.0)


def _compute_auc(df: pd.DataFrame, score_col: str) -> Tuple[Optional[float], int, int]:
    """Compute ROC-AUC on scored (non-NaN) rows when both classes are present."""
    scores = pd.to_numeric(df[score_col], errors="coerce")
    valid = scores.notna()
    n_valid = int(valid.sum())
    n_total = len(df)
    if n_valid == 0:
        return None, 0, n_total
    y_true = (df.loc[valid, "true_label"] == "fake").astype(int)
    if y_true.nunique() < 2:
        return None, n_valid, n_total
    auc = float(roc_auc_score(y_true, scores.loc[valid]))
    return auc, n_valid, n_total


def _fmt_acc(correct: int, total: int, pct: float) -> str:
    if total == 0:
        return "0/0 (N/A)"
    return f"{correct}/{total} ({pct:.1f}%)"


def _fmt_auc(auc: Optional[float], n_valid: int, n_total: int) -> str:
    if auc is None:
        return "N/A"
    suffix = f" [n={n_valid}/{n_total}]" if n_valid < n_total else ""
    return f"{auc:.4f}{suffix}"


def _compare_baseline(val: Optional[float], baseline: float) -> str:
    if val is None:
        return "N/A"
    delta = val - baseline
    if abs(delta) < 1e-4:
        tag = "MATCHES"
    elif delta > 0:
        tag = "BEATS"
    else:
        tag = "UNDERPERFORMS"
    return f"{val:.4f} vs {baseline:.4f} ({delta:+.4f}, {tag})"


def print_full_report(merged: pd.DataFrame) -> None:
    """Print overall metrics, source/generator breakdowns, and baseline comparison."""
    merged = merged.copy()
    merged["generator"] = merged["generator"].fillna("").astype(str).str.strip()

    n_total = len(merged)
    n_real = int((merged["true_label"] == "real").sum())
    n_fake = int((merged["true_label"] == "fake").sum())
    print(f"=== Full Held-Out Comparison (n={n_total}: real={n_real}, fake={n_fake}) ===")

    # 1. Overall Accuracy & ROC-AUC
    overall_rows = []
    overall_aucs: Dict[str, Optional[float]] = {}
    for label, score_col in METHODS:
        c, t, acc = _compute_acc(merged, score_col)
        auc, n_val, _ = _compute_auc(merged, score_col)
        overall_aucs[label] = auc
        n_no_face = int(pd.to_numeric(merged[score_col], errors="coerce").isna().sum())
        overall_rows.append(
            {
                "method": label,
                "acc_at_0.5": _fmt_acc(c, t, acc),
                "roc_auc": _fmt_auc(auc, n_val, t),
                "no_face_detected": n_no_face,
            }
        )
    print("\n=== Overall Metrics (All Videos, 0.5 threshold) ===")
    print(pd.DataFrame(overall_rows).to_string(index=False))

    if "genconvit_verdict" in merged.columns:
        raw_gc_correct = int((merged["genconvit_verdict"].astype(str).str.lower() == merged["true_label"]).sum())
        print(
            f"  Note: GenConViT repo argmax verdict accuracy = "
            f"{raw_gc_correct}/{n_total} ({raw_gc_correct / n_total * 100.0:.1f}%)"
        )

    # 2. Breakdown by Source (sdfvd vs synthforensics)
    real_df = merged[merged["true_label"] == "real"]
    sdfvd_df = merged[merged["source"] == "sdfvd"]
    synth_df = merged[merged["source"] == "synthforensics"]
    synth_vs_real_df = pd.concat([real_df, synth_df], ignore_index=True)

    sdfvd_aucs: Dict[str, Optional[float]] = {}
    source_rows = []
    for label, score_col in METHODS:
        sc, st, sacc = _compute_acc(sdfvd_df, score_col)
        sauc, snv, _ = _compute_auc(sdfvd_df, score_col)
        sdfvd_aucs[label] = sauc

        yc, yt, yacc = _compute_acc(synth_df, score_col)
        yauc, ynv, _ = _compute_auc(synth_vs_real_df, score_col)
        source_rows.append(
            {
                "method": label,
                f"sdfvd_acc (n={st})": _fmt_acc(sc, st, sacc),
                "sdfvd_clean_auc": _fmt_auc(sauc, snv, st),
                f"synth_acc (n={yt})": _fmt_acc(yc, yt, yacc),
                "synth_vs_real_auc": _fmt_auc(yauc, ynv, len(synth_vs_real_df)),
            }
        )
    print("\n=== Breakdown by Source (SDFVD-clean vs SynthForensics) ===")
    print(pd.DataFrame(source_rows).to_string(index=False))

    # 3. Breakdown by Individual Generator
    gen_rows = []
    grouped = merged.groupby(["source", "generator", "true_label"], dropna=False, sort=True)
    for (src, gen, lbl), sub in grouped:
        row: Dict[str, object] = {
            "source": src,
            "generator": gen,
            "true_label": lbl,
            "n": len(sub),
        }
        for label, score_col in METHODS:
            gc, gt, gacc = _compute_acc(sub, score_col)
            row[f"{label}_acc"] = _fmt_acc(gc, gt, gacc)
            if lbl == "fake":
                vs_real = pd.concat([real_df, sub], ignore_index=True)
                gauc, gnv, _ = _compute_auc(vs_real, score_col)
                row[f"{label}_auc_vs_real"] = _fmt_auc(gauc, gnv, len(vs_real))
            else:
                row[f"{label}_auc_vs_real"] = "N/A (real)"
        gen_rows.append(row)

    print("\n=== Breakdown by Generator (Accuracy & ROC-AUC vs Real) ===")
    print(pd.DataFrame(gen_rows).to_string(index=False))

    # 4. Explicit Before/After Comparison Against Production Baseline
    print(
        "\n=== Before / After vs Current Production Baseline "
        f"(Overall AUC {PROD_OVERALL_AUC:.4f}, SDFVD-clean AUC {PROD_SDFVD_CLEAN_AUC:.4f}) ==="
    )
    for label, _ in METHODS:
        ov_str = _compare_baseline(overall_aucs[label], PROD_OVERALL_AUC)
        sd_str = _compare_baseline(sdfvd_aucs[label], PROD_SDFVD_CLEAN_AUC)
        print(f"  {label:<10} | Overall AUC: {ov_str} | SDFVD-clean AUC: {sd_str}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Full 102-video score fusion and ROC-AUC evaluation vs production baseline."
    )
    parser.add_argument(
        "--gend_csv",
        type=Path,
        default=Path("experiments/gend_test/gend_full_results.csv"),
        help="Path to GenD full results CSV.",
    )
    parser.add_argument(
        "--genconvit_csv",
        type=Path,
        default=Path("experiments/genconvit_test/genconvit_full_results.csv"),
        help="Path to GenConViT full results CSV.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/fusion_test/fusion_full_results.csv"),
        help="Output CSV path for merged + fused 102-video results.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gend_csv = resolve_input_path(args.gend_csv)
    genconvit_csv = resolve_input_path(args.genconvit_csv)
    out_path = resolve_output_path(args.out)

    merged = merge_score_csvs(gend_csv, genconvit_csv)
    print_full_report(merged)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)
    print(f"\nSaved full merged fusion CSV to: {out_path}")


if __name__ == "__main__":
    main()
