import random
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

split_df = pd.read_csv("eval_data/split_assignment.csv")
tune_df = split_df[split_df["split"] == "tune"].copy()
tune_paths = set(tune_df["filepath"].tolist())
assert len(tune_paths) == 154, len(tune_paths)
print(f"Loaded expanded tune-set strictly: {len(tune_paths)} videos (102 test videos excluded).")

def get_group(row):
    p = Path(row["filepath"])
    if row["source"] == "sdfvd":
        stem = p.stem
        idx = stem[2:] if stem.startswith("vs") else stem[1:]
        return f"sdfvd_{idx}"
    return f"sf_{p.name.split('_')[0]}"

tune_df["group"] = tune_df.apply(get_group, axis=1)

rng = random.Random(42)
sdfvd_groups = sorted({g for g in tune_df["group"] if g.startswith("sdfvd_")}, key=lambda x: int(x.split("_")[1]))
sf_groups = sorted({g for g in tune_df["group"] if g.startswith("sf_")})
rng.shuffle(sdfvd_groups)
rng.shuffle(sf_groups)

group_to_fold = {}
for i, g in enumerate(sdfvd_groups):
    group_to_fold[g] = i % 5
for i, g in enumerate(sf_groups):
    group_to_fold[g] = i % 5

tune_df["fold"] = tune_df["group"].map(group_to_fold)
print("\nExpanded Tune-set 5-fold composition:")
for f in range(5):
    sub = tune_df[tune_df["fold"] == f]
    c = Counter(zip(sub["class"], sub["source"]))
    print(f"  Fold {f}: N={len(sub)} | {dict(sorted(c.items()))}")

def compute_auc(y_true, y_score):
    mask = ~np.isnan(y_score)
    y_true = np.asarray(y_true)[mask]
    y_score = np.asarray(y_score)[mask]
    n1, n0 = int(np.sum(y_true == 1)), int(np.sum(y_true == 0))
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = rankdata(y_score)
    return float((np.sum(ranks[y_true == 1]) - n1 * (n1 + 1) / 2.0) / (n0 * n1))

def compute_youden(y_true, y_score):
    mask = ~np.isnan(y_score)
    y_true = np.asarray(y_true)[mask]
    y_score = np.asarray(y_score)[mask]
    n1, n0 = int(np.sum(y_true == 1)), int(np.sum(y_true == 0))
    thresholds = np.unique(y_score)
    best_j, best_thr, best_tpr, best_fpr, best_acc = -1.0, 0.5, 0.0, 0.0, 0.0
    for thr in thresholds:
        pred = (y_score >= thr).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1))
        fp = np.sum((pred == 1) & (y_true == 0))
        tn = np.sum((pred == 0) & (y_true == 0))
        tpr, fpr = tp / n1, fp / n0
        j = tpr - fpr
        acc = (tp + tn) / len(y_true)
        if j > best_j:
            best_j, best_thr, best_tpr, best_fpr, best_acc = j, float(thr), float(tpr), float(fpr), float(acc)
    return best_thr, best_j, best_tpr, best_fpr, best_acc

# Assemble tune-set result tables for 0.05, 0.10, 0.15, 0.20 (154 rows each)
new43 = pd.read_csv("eval_results/tune_new43_015.csv")
border2_020 = pd.read_csv("eval_results/tune_border2_020.csv")

def load_tune_results(base_csv, replace_with_020=False):
    df_base = pd.read_csv(base_csv)
    df_111 = df_base[df_base["path"].isin(tune_paths)].copy()
    df_43 = new43.copy()
    if replace_with_020:
        for _, r20 in border2_020.iterrows():
            mask = df_43["path"] == r20["path"]
            for col in df_43.columns:
                if col in r20:
                    df_43.loc[mask, col] = r20[col]
    combined = pd.concat([df_111, df_43], ignore_index=True)
    combined = combined.drop_duplicates(subset=["path"])
    assert len(combined) == 154, f"Expected 154, got {len(combined)}"
    return combined.merge(tune_df[["filepath", "fold"]], left_on="path", right_on="filepath", how="inner")

variants = [
    ("0.05", load_tune_results("eval_results/results_cutoff_005.csv", False)),
    ("0.10", load_tune_results("eval_results/results_cutoff_010.csv", False)),
    ("0.15", load_tune_results("eval_results/results_cutoff_015.csv", False)),
    ("0.20", load_tune_results("eval_results/results_cutoff_020.csv", True)),
]

print("\n=== TASK 5a: 5-FOLD CV ON EXPANDED TUNE-SET (N=154) FOR VISUAL SKIP CUTOFF ===")
cv_store = {}
for lbl, df_t in variants:
    f_aucs, v_aucs_all, v_aucs_tr = [], [], []
    for f in range(5):
        va = df_t[df_t["fold"] == f]
        tr = df_t[df_t["fold"] != f]
        f_aucs.append(compute_auc((va["label"] == "fake").astype(int), va["score"].astype(float)))
        v_aucs_all.append(compute_auc((va["label"] == "fake").astype(int), va["score__visual"].astype(float)))
        v_aucs_tr.append(compute_auc((tr["label"] == "fake").astype(int), tr["score__visual"].astype(float)))
    sk = int(df_t["skipped_agents"].str.contains('"visual"', na=False).sum())
    print(f"\nCutoff {lbl} (skipped={sk}/154 = {sk/154*100:.1f}%):")
    for f in range(5):
        print(f"  Fold {f}: Val Fused AUC={f_aucs[f]:.4f} | Val Visual AUC={v_aucs_all[f]:.4f} | 4-Fold Train Visual AUC={v_aucs_tr[f]:.4f}")
    print(f"  MEAN Val Fused AUC = {np.mean(f_aucs):.4f} (+/- {np.std(f_aucs):.4f})")
    print(f"  MEAN Val Visual AUC = {np.mean(v_aucs_all):.4f} (min={min(v_aucs_all):.4f}) | 4-Fold Train Visual min={min(v_aucs_tr):.4f}")
    cv_store[lbl] = {
        "mean_fused": float(np.mean(f_aucs)),
        "min_val_vis": float(min(v_aucs_all)),
        "df": df_t,
    }

# Select winner: highest mean Val Fused AUC among cutoffs with min_val_vis >= 0.50 (or highest mean_fused if none pass every fold)
eligible = [(v["mean_fused"], k) for k, v in cv_store.items() if v["min_val_vis"] >= 0.50]
if eligible:
    # tie-break toward higher cutoff (more conservative) if exact tie
    best_max = max(x[0] for x in eligible)
    tied = [x[1] for x in eligible if abs(x[0] - best_max) < 1e-9]
    win_lbl = max(tied, key=float)
    print(f"\nWinner (Val Visual >= 0.50 in every fold): {win_lbl} (tied={tied})")
else:
    best_max = max(v["mean_fused"] for v in cv_store.values())
    tied = [k for k, v in cv_store.items() if abs(v["mean_fused"] - best_max) < 1e-9]
    win_lbl = max(tied, key=float)
    print(f"\nNo cutoff had Val Visual >= 0.50 in every fold; highest Mean Fused AUC winner (conservative tie-break): {win_lbl} (tied={tied})")

# Task 5b: Thresholds CV on winning cutoff
df_win = cv_store[win_lbl]["df"]
print(f"\n=== TASK 5b: 5-FOLD CV YOUDEN THRESHOLDS ON EXPANDED TUNE-SET (Cutoff={win_lbl}) ===")
fold_thrs, fold_js, fold_val_aucs, fold_val_accs = [], [], [], []
for f in range(5):
    tr = df_win[df_win["fold"] != f]
    va = df_win[df_win["fold"] == f]
    thr, j_tr, tpr_tr, fpr_tr, acc_tr = compute_youden((tr["label"]=="fake").astype(int), tr["score"].astype(float))
    auc_va = compute_auc((va["label"]=="fake").astype(int), va["score"].astype(float))
    acc_va = float(np.mean(((va["score"].astype(float) >= thr).astype(int)) == (va["label"]=="fake").astype(int)))
    fold_thrs.append(thr)
    fold_js.append(j_tr)
    fold_val_aucs.append(auc_va)
    fold_val_accs.append(acc_va)
    print(f"  Fold {f}: train_youden_thr={thr:.4f} (train J={j_tr:.4f}, train acc={acc_tr*100:.1f}%) | val AUC={auc_va:.4f}, val acc@thr={acc_va*100:.1f}%")

mean_thr = float(np.mean(fold_thrs))
std_thr = float(np.std(fold_thrs))
print(f"\nMean Youden Threshold across 5 tune folds: {mean_thr:.4f} (+/- {std_thr:.4f})")

for w in [0.02, 0.03, 0.04, 0.05]:
    cr, cf = Counter(), Counter()
    for f in range(5):
        va = df_win[df_win["fold"] == f]
        r_thr, f_thr = fold_thrs[f] - w, fold_thrs[f] + w
        for _, r in va.iterrows():
            sc = float(r["score"])
            pred = "REAL" if sc < r_thr else ("FAKE" if sc >= f_thr else "SUSPICIOUS")
            (cr if r["label"] == "real" else cf)[pred] += 1
    susp = cr["SUSPICIOUS"] + cf["SUSPICIOUS"]
    strict_acc = (cr["REAL"] + cf["FAKE"]) / 154.0
    dec_acc = (cr["REAL"] + cf["FAKE"]) / (154 - susp)
    print(f"  +/- {w:.2f} (center {mean_thr:.4f} -> [{mean_thr-w:.4f}, {mean_thr+w:.4f}]): "
          f"Real={dict(cr)} | Fake={dict(cf)} | Susp={susp}/154 ({susp/154*100:.1f}%) | "
          f"StrictAcc={strict_acc*100:.1f}% | DecidedAcc={dec_acc*100:.1f}%")
