"""
Recalibrate fusion real_threshold and fake_threshold using 5-fold CV on the
154-video tune-set ONLY. The 102-video held-out test-set is strictly excluded
and never read or evaluated by this script.
"""

from __future__ import annotations

import json
import math
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import numpy as np
import pandas as pd
import yaml


def load_tune_fused_scores(backend_dir: Path) -> pd.DataFrame:
    """
    Load (or deterministically reconstruct) current fused scores for the 154
    tune-set videos ONLY. Asserts zero overlap with held-out test paths.
    """
    split_df = pd.read_csv(backend_dir / "eval_data" / "split_assignment.csv")
    tune_df = split_df[split_df["split"] == "tune"].copy()
    test_paths = set(split_df[split_df["split"] == "test"]["filepath"].tolist())
    tune_paths = set(tune_df["filepath"].tolist())
    assert len(tune_paths) == 154, f"Expected 154 tune videos, got {len(tune_paths)}"
    assert not (tune_paths & test_paths), "Split integrity error: tune/test overlap"

    cached_path = backend_dir / "diagnostics" / "tune_current_fused_scores.csv"
    if cached_path.exists():
        df = pd.read_csv(cached_path)
        loaded_paths = set(df["path"].tolist())
        if loaded_paths == tune_paths and len(df) == 154:
            assert not (loaded_paths & test_paths)
            return df

    # Reconstruct strictly from tune-only cached features + current agent config
    cfg = yaml.safe_load((backend_dir / "configs" / "config.yaml").read_text(encoding="utf-8"))
    fusion_cfg = cfg["fusion"]
    heads = json.loads((backend_dir / "configs" / "agent_lr_heads.json").read_text(encoding="utf-8"))

    t_cache = pd.read_csv(backend_dir / "diagnostics" / "tune_temporal_fallback_cache.csv")
    t_cache = t_cache[t_cache["path"].isin(tune_paths)].copy()
    v_feat = pd.read_csv(backend_dir / "diagnostics" / "tune_visual_features.csv")
    v_feat = v_feat[v_feat["filepath"].isin(tune_paths)].set_index("filepath")
    u_feat = pd.read_csv(backend_dir / "diagnostics" / "tune_universal_features.csv")
    u_feat = u_feat[u_feat["filepath"].isin(tune_paths)].set_index("filepath")

    df_111 = pd.read_csv(backend_dir / "eval_results" / "results_cutoff_015.csv")
    df_111 = df_111[df_111["path"].isin(tune_paths)]
    df_43 = pd.read_csv(backend_dir / "eval_results" / "tune_new43_015.csv")
    df_43 = df_43[df_43["path"].isin(tune_paths)]
    orig_tune = pd.concat([df_111, df_43], ignore_index=True).drop_duplicates("path").set_index("path")

    uh = heads["universal"]
    u_w = np.array(uh["raw_weights"], dtype=float)
    u_b = float(uh["raw_intercept"])

    base_weights = {
        ag: float(cfg["agents"][ag]["weight"])
        for ag in ["visual", "temporal", "frequency", "audio", "universal"]
    }
    no_face_w = {k: float(v) for k, v in fusion_cfg["no_face_weights"].items()}
    no_audio_w = {k: float(v) for k, v in fusion_cfg["no_audio_weights"].items()}

    rows = []
    for _, r in t_cache.iterrows():
        p = r["path"]
        assert p in tune_paths and p not in test_paths
        profile = r["weight_profile"]
        raw_w = no_face_w if profile == "no_face" else (no_audio_w if profile == "no_audio" else base_weights)

        skipped_str = str(r["skipped_agents"])
        if p in v_feat.index and '"visual"' not in skipped_str:
            vf = v_feat.loc[p]
            v_score = 0.50 * float(vf["effnet_mean"]) + 0.35 * float(vf["xcep_mean"]) + 0.15 * float(vf["clip_mean"])
            cov = float(orig_tune.loc[p, "meta__visual__face_coverage"])
            agr = float(np.clip(1.0 - float(np.std([vf["effnet_mean"], vf["xcep_mean"], vf["clip_mean"]])), 0.0, 1.0))
            v_conf = float(np.clip(cov * 0.5 + agr * 0.5, 0.0, 1.0))
            v_active = True
        else:
            v_score, v_conf, v_active = 0.5, 0.0, False

        uf = u_feat.loc[p]
        u_vec = np.array([uf["clip_score"], uf["fft_score"], uf["cnn_score"]], dtype=float)
        logit = float(np.clip(u_vec @ u_w + u_b, -30.0, 30.0))
        u_score = float(1.0 / (1.0 + math.exp(-logit)))
        u_conf = float(r["conf__universal"])

        t_score, t_conf = float(r["score_flow_only"]), float(r["conf_flow_only"])
        f_score, f_conf = float(r["score__frequency"]), float(r["conf__frequency"])
        a_score, a_conf = float(r["score__audio"]), float(r["conf__audio"])

        agents = {
            "visual": (v_score, v_conf, v_active),
            "temporal": (t_score, t_conf, not bool(r["skipped"])),
            "frequency": (f_score, f_conf, '"frequency"' not in skipped_str),
            "audio": (a_score, a_conf, '"audio"' not in skipped_str),
            "universal": (u_score, u_conf, True),
        }
        w_conf = {
            ag: raw_w[ag] * max(cf, 0.10)
            for ag, (_, cf, act) in agents.items()
            if act and raw_w.get(ag, 0.0) > 0.0
        }
        tw = sum(w_conf.values())
        fused = sum(agents[ag][0] * w for ag, w in w_conf.items()) / tw

        rows.append({
            "path": p,
            "label": r["label"],
            "source": r["source"],
            "fold": int(r["fold"]),
            "weight_profile": profile,
            "score": round(float(fused), 4),
            "score__visual": round(v_score, 4),
            "score__temporal": round(t_score, 4),
            "score__frequency": round(f_score, 4),
            "score__universal": round(u_score, 4),
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(cached_path, index=False)
    return out_df


def eval_threshold_pair(y: np.ndarray, s: np.ndarray, r_thr: float, f_thr: float) -> Dict[str, float]:
    """
    Evaluate a 3-tier threshold pair (REAL < r_thr <= SUSPICIOUS < f_thr <= FAKE):
      - j_real: Youden's J at real_threshold (non-real sensitivity on fakes + real specificity)
      - j_fake: Youden's J at fake_threshold (strict fake sensitivity + non-fake specificity on reals)
      - j_mean: 0.5 * (j_real + j_fake)
      - j_strict: strict_sensitivity + strict_specificity - 1
      - bal_acc_strict: 0.5 * (strict_sensitivity + strict_specificity)
      - bal_acc_decided: 0.5 * (decided_tpr + decided_tnr) excluding SUSPICIOUS
    """
    n1 = max(int(np.sum(y == 1)), 1)
    n0 = max(int(np.sum(y == 0)), 1)

    tp_strict = int(np.sum((s >= f_thr) & (y == 1)))
    tn_strict = int(np.sum((s < r_thr) & (y == 0)))
    fp_strict = int(np.sum((s >= f_thr) & (y == 0)))
    fn_strict = int(np.sum((s < r_thr) & (y == 1)))

    tpr_strict = tp_strict / n1
    tnr_strict = tn_strict / n0
    j_strict = tpr_strict + tnr_strict - 1.0
    bal_acc_strict = 0.5 * (tpr_strict + tnr_strict)

    tpr_nonreal = float(np.sum((s >= r_thr) & (y == 1))) / n1
    tnr_nonfake = float(np.sum((s < f_thr) & (y == 0))) / n0

    j_real = tpr_nonreal + tnr_strict - 1.0
    j_fake = tpr_strict + tnr_nonfake - 1.0
    j_mean = 0.5 * (j_real + j_fake)

    dec_pos = tp_strict + fn_strict
    dec_neg = tn_strict + fp_strict
    dec_tpr = tp_strict / dec_pos if dec_pos > 0 else 0.0
    dec_tnr = tn_strict / dec_neg if dec_neg > 0 else 0.0
    bal_acc_decided = 0.5 * (dec_tpr + dec_tnr)

    strict_acc = (tp_strict + tn_strict) / len(y)
    decided_acc = (tp_strict + tn_strict) / max(tp_strict + tn_strict + fp_strict + fn_strict, 1)
    susp_rate = float(np.mean((s >= r_thr) & (s < f_thr)))

    return {
        "j_real": float(j_real),
        "j_fake": float(j_fake),
        "j_mean": float(j_mean),
        "j_strict": float(j_strict),
        "bal_acc_strict": float(bal_acc_strict),
        "bal_acc_decided": float(bal_acc_decided),
        "strict_acc": float(strict_acc),
        "decided_acc": float(decided_acc),
        "susp_rate": float(susp_rate),
    }


def backup_and_update_config(backend_dir: Path, real_thr: float, fake_thr: float) -> Path:
    config_path = backend_dir / "configs" / "config.yaml"
    backup_path = backend_dir / "diagnostics" / "backup_before_fixes" / "config_5.yaml"
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, backup_path)

    content = config_path.read_text(encoding="utf-8")
    new_block = (
        "fusion:\n"
        "  # Thresholds for final verdict (5-fold tune-CV grid Youden recalibration)\n"
        f"  fake_threshold: {fake_thr:.4f}      # Score >= {fake_thr:.4f} → FAKE\n"
        f"  real_threshold: {real_thr:.4f}      # Score < {real_thr:.4f} → REAL\n"
        f"                              # [{real_thr:.4f}, {fake_thr:.4f}) → SUSPICIOUS"
    )
    pattern = re.compile(
        r"fusion:\s*\n(?:\s*#.*\n)*\s*fake_threshold:.*\n\s*real_threshold:.*(?:\n\s*#.*)?",
        re.MULTILINE,
    )
    updated, n_subs = pattern.subn(new_block, content, count=1)
    if n_subs != 1:
        raise RuntimeError(f"Expected 1 fusion threshold block replacement in {config_path}, got {n_subs}")

    config_path.write_text(updated, encoding="utf-8")
    return backup_path


def main() -> None:
    df = load_tune_fused_scores(_BACKEND_DIR)
    print(f"Loaded tune-set fused scores: N={len(df)} (real={int((df['label']=='real').sum())}, fake={int((df['label']=='fake').sum())})")
    print("Test-set (102 held-out videos) completely untouched.")

    r_grid = np.round(np.arange(0.10, 0.45 + 1e-9, 0.005), 4)
    f_grid = np.round(np.arange(0.15, 0.60 + 1e-9, 0.005), 4)
    min_gap, max_gap = 0.04, 0.10

    fold_results: List[Dict[str, float]] = []
    print("\n=== 5-FOLD CV THRESHOLD GRID SEARCH (TUNE-SET ONLY) ===")
    for f in range(5):
        tr = df[df["fold"] != f]
        va = df[df["fold"] == f]
        y_tr, s_tr = (tr["label"] == "fake").astype(int).values, tr["score"].astype(float).values
        y_va, s_va = (va["label"] == "fake").astype(int).values, va["score"].astype(float).values

        best = None
        for rt in r_grid:
            for ft in f_grid:
                gap = round(float(ft - rt), 4)
                if gap < min_gap or gap > max_gap:
                    continue
                m_tr = eval_threshold_pair(y_tr, s_tr, float(rt), float(ft))
                # Optimize 3-tier boundary Youden's J + strict balanced accuracy tie-break
                key = (round(m_tr["j_mean"], 6), round(m_tr["bal_acc_strict"], 6), -gap)
                if best is None or key > best[0]:
                    best = (key, float(rt), float(ft), m_tr)

        _, rt_win, ft_win, m_tr = best
        m_va = eval_threshold_pair(y_va, s_va, rt_win, ft_win)
        fold_results.append({
            "fold": f,
            "real_thr": rt_win,
            "fake_thr": ft_win,
            "train_j_mean": m_tr["j_mean"],
            "train_bal_acc": m_tr["bal_acc_strict"],
            "val_j_mean": m_va["j_mean"],
            "val_j_strict": m_va["j_strict"],
            "val_bal_acc": m_va["bal_acc_strict"],
            "val_strict_acc": m_va["strict_acc"],
            "val_decided_acc": m_va["decided_acc"],
            "val_susp_rate": m_va["susp_rate"],
        })
        print(
            f"  Fold {f}: real_thr={rt_win:.4f}, fake_thr={ft_win:.4f} (gap={ft_win-rt_win:.4f}) | "
            f"train_J={m_tr['j_mean']:.4f} (bal_acc={m_tr['bal_acc_strict']*100:.1f}%) | "
            f"val_J_strict={m_va['j_strict']:.4f}, val_bal_acc={m_va['bal_acc_strict']*100:.1f}%, "
            f"val_strict_acc={m_va['strict_acc']*100:.1f}%, val_decided_acc={m_va['decided_acc']*100:.1f}%, "
            f"val_susp={m_va['susp_rate']*100:.1f}%"
        )

    final_real_thr = round(float(np.mean([r["real_thr"] for r in fold_results])), 4)
    final_fake_thr = round(float(np.mean([r["fake_thr"] for r in fold_results])), 4)
    mean_cv_bal_acc = float(np.mean([r["val_bal_acc"] for r in fold_results]))
    mean_cv_strict_acc = float(np.mean([r["val_strict_acc"] for r in fold_results]))
    mean_cv_dec_acc = float(np.mean([r["val_decided_acc"] for r in fold_results]))
    mean_cv_susp = float(np.mean([r["val_susp_rate"] for r in fold_results]))

    print("\n=== AVERAGED 5-FOLD CV THRESHOLDS & ESTIMATED CV ACCURACY ===")
    print(f"  Final real_threshold : {final_real_thr:.4f} (± {np.std([r['real_thr'] for r in fold_results]):.4f})")
    print(f"  Final fake_threshold : {final_fake_thr:.4f} (± {np.std([r['fake_thr'] for r in fold_results]):.4f})")
    print(f"  SUSPICIOUS band      : [{final_real_thr:.4f}, {final_fake_thr:.4f}) (width={final_fake_thr-final_real_thr:.4f})")
    print(f"  Est. CV Balanced Acc : {mean_cv_bal_acc*100:.1f}%")
    print(f"  Est. CV Strict Acc   : {mean_cv_strict_acc*100:.1f}%")
    print(f"  Est. CV Decided Acc  : {mean_cv_dec_acc*100:.1f}% (avg SUSPICIOUS={mean_cv_susp*100:.1f}%)")

    backup_path = backup_and_update_config(_BACKEND_DIR, final_real_thr, final_fake_thr)
    print(f"\nBacked up config to: {backup_path}")
    print(f"Updated configs/config.yaml -> real_threshold={final_real_thr:.4f}, fake_threshold={final_fake_thr:.4f}")


if __name__ == "__main__":
    main()
