from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import numpy as np
import pandas as pd
from loguru import logger
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

logger.remove()
logger.add(sys.stderr, level="WARNING")

from core.video_loader import VideoLoader
from core.preprocessor import Preprocessor
from agents.visual_agent import VisualAgent
from agents.universal_agent import UniversalAgent


def compute_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n1 = int(np.sum(y_true == 1))
    n0 = int(np.sum(y_true == 0))
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(y_score)
    return float((np.sum(ranks[y_true == 1]) - n1 * (n1 + 1) / 2.0) / (n0 * n1))


def assign_tune_folds(tune_df: pd.DataFrame) -> pd.DataFrame:
    def get_group(row):
        p = Path(row["filepath"])
        if row["source"] == "sdfvd":
            stem = p.stem
            idx = stem[2:] if stem.startswith("vs") else stem[1:]
            return f"sdfvd_{idx}"
        return f"sf_{p.name.split('_')[0]}"

    tune_df = tune_df.copy()
    tune_df["group"] = tune_df.apply(get_group, axis=1)

    rng = random.Random(42)
    sdfvd_groups = sorted(
        {g for g in tune_df["group"] if g.startswith("sdfvd_")},
        key=lambda x: int(x.split("_")[1]),
    )
    sf_groups = sorted({g for g in tune_df["group"] if g.startswith("sf_")})
    rng.shuffle(sdfvd_groups)
    rng.shuffle(sf_groups)

    group_to_fold = {}
    for i, g in enumerate(sdfvd_groups):
        group_to_fold[g] = i % 5
    for i, g in enumerate(sf_groups):
        group_to_fold[g] = i % 5

    tune_df["fold"] = tune_df["group"].map(group_to_fold)
    return tune_df


def train_and_eval_agent(
    agent_name: str,
    df_feat: pd.DataFrame,
    feature_names: list[str],
    fixed_weights: list[float],
) -> dict:
    X = df_feat[feature_names].astype(float).values
    y = (df_feat["class"] == "fake").astype(int).values
    folds = df_feat["fold"].astype(int).values

    fw = np.array(fixed_weights, dtype=float)
    fw = fw / fw.sum()
    fixed_scores = X @ fw

    print(f"\n=== {agent_name.upper()} 5-FOLD CV ON TUNE-SET (N={len(df_feat)}: {(y==0).sum()} real, {(y==1).sum()} fake) ===")
    cv_rows = []
    oof_preds = np.zeros(len(df_feat), dtype=float)

    for f in range(5):
        tr_idx = folds != f
        va_idx = folds == f
        y_tr, y_va = y[tr_idx], y[va_idx]
        X_tr, X_va = X[tr_idx], X[va_idx]

        fixed_auc_va = compute_auc(y_va, fixed_scores[va_idx])

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)

        lr = LogisticRegression(class_weight="balanced", C=1.0, solver="lbfgs", max_iter=1000)
        lr.fit(X_tr_s, y_tr)

        p_tr = lr.predict_proba(X_tr_s)[:, 1]
        p_va = lr.predict_proba(X_va_s)[:, 1]
        oof_preds[va_idx] = p_va

        tr_auc = compute_auc(y_tr, p_tr)
        va_auc = compute_auc(y_va, p_va)
        cv_rows.append({
            "fold": f,
            "n_val": int(va_idx.sum()),
            "n_real": int((y_va == 0).sum()),
            "n_fake": int((y_va == 1).sum()),
            "fixed_val_auc": fixed_auc_va,
            "lr_train_auc": tr_auc,
            "lr_val_auc": va_auc,
        })
        print(
            f"  Fold {f} (N_val={int(va_idx.sum()):2d}: {(y_va==0).sum()}R/{(y_va==1).sum()}F): "
            f"fixed_val_AUC={fixed_auc_va:.4f} | LR_train_AUC={tr_auc:.4f} | LR_val_AUC={va_auc:.4f}"
        )

    valid_fixed = [r["fixed_val_auc"] for r in cv_rows if not np.isnan(r["fixed_val_auc"])]
    valid_lr_val = [r["lr_val_auc"] for r in cv_rows if not np.isnan(r["lr_val_auc"])]
    valid_lr_tr = [r["lr_train_auc"] for r in cv_rows if not np.isnan(r["lr_train_auc"])]

    oof_fixed_auc = compute_auc(y, fixed_scores)
    oof_lr_auc = compute_auc(y, oof_preds)

    print(
        f"  MEAN 5-fold: fixed_AUC={np.mean(valid_fixed):.4f} (+/- {np.std(valid_fixed):.4f}) | "
        f"LR_train_AUC={np.mean(valid_lr_tr):.4f} | LR_val_AUC={np.mean(valid_lr_val):.4f} (+/- {np.std(valid_lr_val):.4f})"
    )
    print(f"  POOLED OOF AUC: fixed={oof_fixed_auc:.4f} vs LR_OOF={oof_lr_auc:.4f}")

    # Refit on FULL tune-set (CV was for validation only)
    full_scaler = StandardScaler()
    X_full_s = full_scaler.fit_transform(X)
    full_lr = LogisticRegression(class_weight="balanced", C=1.0, solver="lbfgs", max_iter=1000)
    full_lr.fit(X_full_s, y)

    coefs_scaled = full_lr.coef_[0].tolist()
    intercept_scaled = float(full_lr.intercept_[0])
    means = full_scaler.mean_.tolist()
    scales = full_scaler.scale_.tolist()

    # Exact algebraic conversion to raw unscaled feature space:
    # z = sum_i (coef_i / scale_i) * x_i + (intercept - sum_i coef_i * mean_i / scale_i)
    raw_weights = [float(c / s) for c, s in zip(coefs_scaled, scales)]
    raw_intercept = float(
        intercept_scaled - sum(c * m / s for c, m, s in zip(coefs_scaled, means, scales))
    )

    print(f"  FULL TUNE REFIT ({agent_name}):")
    for fname, cs, rw in zip(feature_names, coefs_scaled, raw_weights):
        print(f"    {fname:16s}: scaled_coef={cs:+.6f} | raw_weight={rw:+.6f}")
    print(f"    intercept       : scaled={intercept_scaled:+.6f} | raw={raw_intercept:+.6f}")

    return {
        "feature_names": feature_names,
        "n_train": int(len(df_feat)),
        "n_real": int((y == 0).sum()),
        "n_fake": int((y == 1).sum()),
        "fixed_weights_baseline": fw.tolist(),
        "cv_folds": cv_rows,
        "cv_summary": {
            "mean_fixed_val_auc": float(np.mean(valid_fixed)),
            "mean_lr_train_auc": float(np.mean(valid_lr_tr)),
            "mean_lr_val_auc": float(np.mean(valid_lr_val)),
            "std_lr_val_auc": float(np.std(valid_lr_val)),
            "oof_fixed_auc": float(oof_fixed_auc),
            "oof_lr_auc": float(oof_lr_auc),
        },
        "scaler_mean": means,
        "scaler_scale": scales,
        "coef_scaled": coefs_scaled,
        "intercept_scaled": intercept_scaled,
        "raw_weights": raw_weights,
        "raw_intercept": raw_intercept,
    }


def main():
    split_df = pd.read_csv("eval_data/split_assignment.csv")
    tune_df = split_df[split_df["split"] == "tune"].copy()
    assert len(tune_df) == 154, f"Expected 154 tune videos, got {len(tune_df)}"
    tune_df = assign_tune_folds(tune_df)

    print(f"Extracting Visual & Universal features over {len(tune_df)} tune-set videos (test-set untouched)...")
    loader = VideoLoader()
    prep = Preprocessor()
    visual_agent = VisualAgent()
    universal_agent = UniversalAgent()

    vis_rows = []
    uni_rows = []

    t0 = time.perf_counter()
    for idx, (_, row) in enumerate(tune_df.iterrows(), 1):
        fpath = row["filepath"]
        vd = loader.load(fpath)
        pd_data = prep.run(vd)

        v_vec = visual_agent.extract_features(pd_data)
        u_vec = universal_agent.extract_features(pd_data)

        if v_vec is not None:
            vis_rows.append({
                "filepath": fpath,
                "class": row["class"],
                "source": row["source"],
                "fold": int(row["fold"]),
                "effnet_mean": v_vec[0],
                "xcep_mean": v_vec[1],
                "clip_mean": v_vec[2],
            })
        if u_vec is not None:
            uni_rows.append({
                "filepath": fpath,
                "class": row["class"],
                "source": row["source"],
                "fold": int(row["fold"]),
                "clip_score": u_vec[0],
                "fft_score": u_vec[1],
                "cnn_score": u_vec[2],
            })

        if idx % 25 == 0 or idx == len(tune_df):
            elapsed = time.perf_counter() - t0
            print(f"  [{idx}/{len(tune_df)}] visual_active={len(vis_rows)} | universal_active={len(uni_rows)} | elapsed={elapsed:.1f}s")

    df_vis = pd.DataFrame(vis_rows)
    df_uni = pd.DataFrame(uni_rows)
    df_vis.to_csv("diagnostics/tune_visual_features.csv", index=False)
    df_uni.to_csv("diagnostics/tune_universal_features.csv", index=False)

    vis_res = train_and_eval_agent(
        "visual",
        df_vis,
        ["effnet_mean", "xcep_mean", "clip_mean"],
        [0.50, 0.35, 0.15],
    )
    uni_res = train_and_eval_agent(
        "universal",
        df_uni,
        ["clip_score", "fft_score", "cnn_score"],
        [0.25, 0.25, 0.35],
    )

    out_payload = {
        "trained_on": "eval_data/split_assignment.csv (split=='tune', N=154)",
        "visual": vis_res,
        "universal": uni_res,
    }
    out_path = Path("configs/agent_lr_heads.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\nSaved trained LR heads to {out_path}")


if __name__ == "__main__":
    main()
