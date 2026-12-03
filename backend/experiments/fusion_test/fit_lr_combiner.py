"""Fit a 5-feature LogisticRegression combiner on the 154-video tune-set and evaluate ONCE on the 102-video held-out test-set.

Features (5):
  - clip_score      (UniversalAgent CLIP ViT-B/32 cosine signal)
  - fft_score       (UniversalAgent global FFT signal)
  - cnn_score       (UniversalAgent CNNDetection ResNet50 signal)
  - gend_score      (GenD_CLIP_L_14 face-cropped mean P(fake))
  - genconvit_score (GenConViT ED+VAE MediaPipe face-cropped score)

Strict leak-free split discipline:
  - Standardization (StandardScaler) and LogisticRegression are fit ONLY on the
    tune-set (N=154), matching `evaluation/train_agent_heads.py`
    (StandardScaler + LogisticRegression(class_weight="balanced", C=1.0,
    solver="lbfgs", max_iter=1000)).
  - Evaluated once on the 102-video held-out test-set and compared directly
    against Fused-Avg, Fused-Max, individual models, and the production baseline
    (Overall AUC 0.6549, SDFVD-clean AUC 0.6281).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from combine_scores import resolve_input_path, resolve_output_path, verdict_from_score  # noqa: E402
from combine_scores_full import (  # noqa: E402
    PROD_OVERALL_AUC,
    PROD_SDFVD_CLEAN_AUC,
    _compare_baseline,
    _compute_acc,
    _compute_auc,
    _fmt_acc,
    _fmt_auc,
)

FEATURE_COLS: List[str] = [
    "clip_score",
    "fft_score",
    "cnn_score",
    "gend_score",
    "genconvit_score",
]

REPORT_METHODS: Tuple[Tuple[str, str], ...] = (
    ("GenD", "gend_score"),
    ("GenConViT", "genconvit_score"),
    ("Fused-Avg", "fused_score_avg"),
    ("Fused-Max", "fused_score_max"),
    ("Fused-LR", "fused_score_lr"),
)


def _check_path_overlap(name_a: str, paths_a: set, name_b: str, paths_b: set) -> None:
    only_a = sorted(paths_a - paths_b)
    only_b = sorted(paths_b - paths_a)
    if only_a or only_b:
        print(f"[WARN] Path mismatch between {name_a} and {name_b}:")
        if only_a:
            print(f"  Only in {name_a} ({len(only_a)}): {only_a[:5]}")
        if only_b:
            print(f"  Only in {name_b} ({len(only_b)}): {only_b[:5]}")


def load_tune_features(
    universal_csv: Path,
    gend_csv: Path,
    genconvit_csv: Path,
) -> pd.DataFrame:
    """Merge tune-set Universal (clip, fft, cnn), GenD, and GenConViT features by path."""
    u_df = pd.read_csv(universal_csv).rename(columns={"filepath": "path"})
    g_df = pd.read_csv(gend_csv)
    c_df = pd.read_csv(genconvit_csv)

    _check_path_overlap("tune_universal", set(u_df["path"]), "gend_tune", set(g_df["path"]))
    _check_path_overlap("tune_universal", set(u_df["path"]), "genconvit_tune", set(c_df["path"]))

    u_cols = ["path", "clip_score", "fft_score", "cnn_score"]
    if "fold" in u_df.columns:
        u_cols.append("fold")

    merged = g_df.merge(c_df[["path", "genconvit_score", "genconvit_verdict"]], on="path", how="inner")
    merged = merged.merge(u_df[u_cols], on="path", how="inner")

    merged["true_label"] = merged["true_label"].astype(str).str.strip().str.lower()
    merged["source"] = merged["source"].fillna("").astype(str).str.strip().str.lower()
    if "generator" in merged.columns:
        merged["generator"] = merged["generator"].fillna("").astype(str).str.strip()
    else:
        merged["generator"] = ""

    for col in FEATURE_COLS:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    return merged


def load_test_features(
    universal_csv: Path,
    gend_csv: Path,
    genconvit_csv: Path,
) -> pd.DataFrame:
    """Merge test-set Universal (meta__universal__*), GenD, and GenConViT features by path."""
    u_df = pd.read_csv(universal_csv).rename(
        columns={
            "meta__universal__clip_score": "clip_score",
            "meta__universal__fft_score": "fft_score",
            "meta__universal__cnn_score": "cnn_score",
        }
    )
    g_df = pd.read_csv(gend_csv)
    c_df = pd.read_csv(genconvit_csv)

    _check_path_overlap("test_universal", set(u_df["path"]), "gend_full", set(g_df["path"]))
    _check_path_overlap("test_universal", set(u_df["path"]), "genconvit_full", set(c_df["path"]))

    merged = g_df.merge(c_df[["path", "genconvit_score", "genconvit_verdict"]], on="path", how="inner")
    merged = merged.merge(u_df[["path", "clip_score", "fft_score", "cnn_score"]], on="path", how="inner")

    merged["true_label"] = merged["true_label"].astype(str).str.strip().str.lower()
    merged["source"] = merged["source"].fillna("").astype(str).str.strip().str.lower()
    if "generator" in merged.columns:
        merged["generator"] = merged["generator"].fillna("").astype(str).str.strip()
    else:
        merged["generator"] = ""

    for col in FEATURE_COLS:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")

    pair = merged[["gend_score", "genconvit_score"]]
    merged["fused_score_avg"] = pair.mean(axis=1, skipna=True).round(6)
    merged["fused_score_max"] = pair.max(axis=1, skipna=True).round(6)
    merged["fused_verdict_avg"] = merged["fused_score_avg"].apply(verdict_from_score)
    merged["fused_verdict_max"] = merged["fused_score_max"].apply(verdict_from_score)
    return merged


def fit_tune_lr(tune_df: pd.DataFrame) -> Tuple[StandardScaler, LogisticRegression]:
    """Fit StandardScaler + LogisticRegression strictly on the tune-set."""
    complete_mask = tune_df[FEATURE_COLS].notna().all(axis=1)
    n_dropped = int((~complete_mask).sum())
    if n_dropped > 0:
        print(f"[WARN] Dropping {n_dropped}/{len(tune_df)} tune rows with missing/no-face features before LR fit.")
    fit_df = tune_df[complete_mask].reset_index(drop=True)

    X = fit_df[FEATURE_COLS].astype(float).values
    y = (fit_df["true_label"] == "fake").astype(int).values

    # Optional leak-free 5-fold CV diagnostic on tune-set if 'fold' column exists.
    if "fold" in fit_df.columns and fit_df["fold"].notna().all():
        folds = fit_df["fold"].astype(int).values
        oof = np.zeros(len(fit_df), dtype=float)
        for f in sorted(np.unique(folds)):
            tr = folds != f
            va = folds == f
            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X[tr])
            X_va_s = sc.transform(X[va])
            lr_f = LogisticRegression(class_weight="balanced", C=1.0, solver="lbfgs", max_iter=1000)
            lr_f.fit(X_tr_s, y[tr])
            oof[va] = lr_f.predict_proba(X_va_s)[:, 1]
        oof_auc = float(roc_auc_score(y, oof))
        print(f"Tune-set 5-fold CV OOF ROC-AUC (N={len(fit_df)}: {(y==0).sum()} real, {(y==1).sum()} fake): {oof_auc:.4f}")

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    lr = LogisticRegression(class_weight="balanced", C=1.0, solver="lbfgs", max_iter=1000)
    lr.fit(X_s, y)

    train_auc = float(roc_auc_score(y, lr.predict_proba(X_s)[:, 1]))
    print(f"Tune-set full fit ROC-AUC (N={len(fit_df)}): {train_auc:.4f}")
    return scaler, lr


def print_learned_weights(scaler: StandardScaler, lr: LogisticRegression) -> None:
    """Print both standardized coefficients and raw-feature equivalent weights."""
    coef_s = lr.coef_[0]
    intercept_s = float(lr.intercept_[0])
    raw_weights = coef_s / scaler.scale_
    raw_intercept = float(intercept_s - np.sum(coef_s * scaler.mean_ / scaler.scale_))

    weight_rows = []
    for i, feat in enumerate(FEATURE_COLS):
        weight_rows.append(
            {
                "feature": feat,
                "coef_scaled": round(float(coef_s[i]), 6),
                "raw_weight": round(float(raw_weights[i]), 6),
                "tune_mean": round(float(scaler.mean_[i]), 6),
                "tune_std": round(float(scaler.scale_[i]), 6),
            }
        )
    print("\n=== Fitted 5-Feature LogisticRegression Coefficients (Tune-Set) ===")
    print(pd.DataFrame(weight_rows).to_string(index=False))
    print(f"  intercept_scaled = {intercept_s:.6f}")
    print(f"  raw_intercept    = {raw_intercept:.6f}")


def print_test_report(test_df: pd.DataFrame) -> None:
    """Print held-out test metrics matching combine_scores_full.py format."""
    n_total = len(test_df)
    n_real = int((test_df["true_label"] == "real").sum())
    n_fake = int((test_df["true_label"] == "fake").sum())
    print(f"\n=== Held-Out Test Evaluation (n={n_total}: real={n_real}, fake={n_fake}) ===")

    overall_rows = []
    overall_aucs: Dict[str, Optional[float]] = {}
    for label, score_col in REPORT_METHODS:
        c, t, acc = _compute_acc(test_df, score_col)
        auc, n_val, _ = _compute_auc(test_df, score_col)
        overall_aucs[label] = auc
        n_no_face = int(pd.to_numeric(test_df[score_col], errors="coerce").isna().sum())
        overall_rows.append(
            {
                "method": label,
                "acc_at_0.5": _fmt_acc(c, t, acc),
                "roc_auc": _fmt_auc(auc, n_val, t),
                "no_face_detected": n_no_face,
            }
        )
    print("\n=== Overall Metrics (All Test Videos, 0.5 threshold) ===")
    print(pd.DataFrame(overall_rows).to_string(index=False))

    real_df = test_df[test_df["true_label"] == "real"]
    sdfvd_df = test_df[test_df["source"] == "sdfvd"]
    synth_df = test_df[test_df["source"] == "synthforensics"]
    synth_vs_real_df = pd.concat([real_df, synth_df], ignore_index=True)

    sdfvd_aucs: Dict[str, Optional[float]] = {}
    source_rows = []
    for label, score_col in REPORT_METHODS:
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

    gen_rows = []
    grouped = test_df.groupby(["source", "generator", "true_label"], dropna=False, sort=True)
    for (src, gen, lbl), sub in grouped:
        row: Dict[str, object] = {
            "source": src,
            "generator": gen,
            "true_label": lbl,
            "n": len(sub),
        }
        for label, score_col in REPORT_METHODS:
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

    print(
        "\n=== Comparison vs Production Baseline "
        f"(Overall AUC {PROD_OVERALL_AUC:.4f}, SDFVD-clean AUC {PROD_SDFVD_CLEAN_AUC:.4f}) ==="
    )
    for label, _ in REPORT_METHODS:
        ov_str = _compare_baseline(overall_aucs[label], PROD_OVERALL_AUC)
        sd_str = _compare_baseline(sdfvd_aucs[label], PROD_SDFVD_CLEAN_AUC)
        print(f"  {label:<10} | Overall AUC: {ov_str} | SDFVD-clean AUC: {sd_str}")

    lr_ov = overall_aucs["Fused-LR"]
    avg_ov = overall_aucs["Fused-Avg"]
    max_ov = overall_aucs["Fused-Max"]
    if lr_ov is not None and avg_ov is not None and max_ov is not None:
        print(
            f"\n  Fused-LR vs Fused-Avg ({avg_ov:.4f}): {lr_ov - avg_ov:+.4f} | "
            f"vs Fused-Max ({max_ov:.4f}): {lr_ov - max_ov:+.4f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit 5-feature LR combiner on tune-set (n=154) and evaluate ONCE on test-set (n=102)."
    )
    parser.add_argument(
        "--tune_universal",
        type=Path,
        default=Path("diagnostics/tune_universal_features.csv"),
        help="Tune-set Universal features CSV (default: diagnostics/tune_universal_features.csv).",
    )
    parser.add_argument(
        "--tune_gend",
        type=Path,
        default=Path("experiments/gend_test/gend_tune_results.csv"),
        help="Tune-set GenD results CSV (default: experiments/gend_test/gend_tune_results.csv).",
    )
    parser.add_argument(
        "--tune_genconvit",
        type=Path,
        default=Path("experiments/genconvit_test/genconvit_tune_results.csv"),
        help="Tune-set GenConViT results CSV (default: experiments/genconvit_test/genconvit_tune_results.csv).",
    )
    parser.add_argument(
        "--test_universal",
        type=Path,
        default=Path("eval_results/test_recalibrated_results.csv"),
        help="Test-set Universal metadata CSV (default: eval_results/test_recalibrated_results.csv).",
    )
    parser.add_argument(
        "--test_gend",
        type=Path,
        default=Path("experiments/gend_test/gend_full_results.csv"),
        help="Test-set GenD full results CSV (default: experiments/gend_test/gend_full_results.csv).",
    )
    parser.add_argument(
        "--test_genconvit",
        type=Path,
        default=Path("experiments/genconvit_test/genconvit_full_results.csv"),
        help="Test-set GenConViT full results CSV (default: experiments/genconvit_test/genconvit_full_results.csv).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/fusion_test/fusion_lr_results.csv"),
        help="Output CSV path for test-set predictions (default: experiments/fusion_test/fusion_lr_results.csv).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tune_df = load_tune_features(
        resolve_input_path(args.tune_universal),
        resolve_input_path(args.tune_gend),
        resolve_input_path(args.tune_genconvit),
    )
    print(f"Loaded tune-set merged rows: {len(tune_df)}")

    scaler, lr = fit_tune_lr(tune_df)
    print_learned_weights(scaler, lr)

    test_df = load_test_features(
        resolve_input_path(args.test_universal),
        resolve_input_path(args.test_gend),
        resolve_input_path(args.test_genconvit),
    )
    print(f"\nLoaded test-set merged rows: {len(test_df)}")

    valid_test = test_df[FEATURE_COLS].notna().all(axis=1)
    if not valid_test.all():
        n_miss = int((~valid_test).sum())
        print(f"[WARN] {n_miss}/{len(test_df)} test rows have NaN features -> fused_score_lr=NaN.")
    test_df["fused_score_lr"] = np.nan
    if valid_test.any():
        X_test_s = scaler.transform(test_df.loc[valid_test, FEATURE_COLS].astype(float).values)
        test_df.loc[valid_test, "fused_score_lr"] = np.round(lr.predict_proba(X_test_s)[:, 1], 6)
    test_df["fused_verdict_lr"] = test_df["fused_score_lr"].apply(verdict_from_score)

    print_test_report(test_df)

    out_path = resolve_output_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    test_df.to_csv(out_path, index=False)
    print(f"\nSaved held-out LR fusion results to: {out_path}")


if __name__ == "__main__":
    main()
