import numpy as np
import pandas as pd
from scipy.stats import rankdata

df = pd.read_csv("diagnostics/tune_temporal_fallback_cache.csv")
print("In Temporal-Fallback (N=76): mean abs(flow_only - combined) =",
      (df[df["is_fallback"]]["score_flow_only"] - df[df["is_fallback"]]["score_combined"]).abs().mean())
print("Fallback td_score_raw stats:", df[df["is_fallback"]]["td_score_raw"].describe().to_dict())

# Also check the 10 videos in Visual-Skipped where Temporal was NOT fallback (is_fallback == False)
diff_mask = df["was_vis_skip"] & (~df["is_fallback"])
print(f"Videos in Visual-Skipped (N=86) that used face_roi Temporal (N={int(diff_mask.sum())}):")
for _, r in df[diff_mask].iterrows():
    print(f"  {r['path']}: label={r['label']} | flow_only={r['score_flow_only']:.4f} | combined={r['score_combined']:.4f}")

def auc(y, s):
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1))

configs = [
    ("Baseline (t=0.00, f=0.25, u=0.40)", 0.00, 0.25, 0.40),
    ("Cand 1   (t=0.15, f=0.35, u=0.15)", 0.15, 0.35, 0.15),
    ("Cand 2   (t=0.20, f=0.30, u=0.15)", 0.20, 0.30, 0.15),
    ("Cand 3   (t=0.20, f=0.35, u=0.10)", 0.20, 0.35, 0.10),
    ("Cand 4   (t=0.25, f=0.30, u=0.10)", 0.25, 0.30, 0.10),
]

for mode in ["score_flow_only", "score_combined"]:
    conf_col = "conf_flow_only" if mode == "score_flow_only" else "conf_combined"
    print(f"\n=== Tune Fused 5-Fold CV with {mode} ===")
    for cname, wt, wf, wu in configs:
        scores = []
        for _, r in df.iterrows():
            if r["weight_profile"] != "no_face":
                scores.append(float(r["orig_fused"]))
            else:
                sk = str(r["skipped_agents"])
                w_map = {"visual": 0.20, "temporal": wt, "frequency": wf, "audio": 0.15, "universal": wu}
                active_w = {}
                for ag, bw in w_map.items():
                    if bw <= 0:
                        continue
                    if ag == "temporal":
                        if r["skipped"]:
                            continue
                        sc, cf = float(r[mode]), float(r[conf_col])
                    elif f'"{ag}"' in sk:
                        continue
                    else:
                        sc, cf = float(r[f"score__{ag}"]), float(r[f"conf__{ag}"])
                    active_w[ag] = (sc, bw * max(cf, 0.10))
                tw = sum(v[1] for v in active_w.values())
                scores.append(sum(v[0] * v[1] for v in active_w.values()) / tw)
        df["sim"] = scores
        f_aucs = [auc((df[df["fold"] == f]["label"] == "fake").astype(int).values, df[df["fold"] == f]["sim"].values) for f in range(5)]
        nf_mask = df["was_vis_skip"]
        nf_auc = auc((df[nf_mask]["label"] == "fake").astype(int).values, df[nf_mask]["sim"].values)
        all_auc = auc((df["label"] == "fake").astype(int).values, df["sim"].values)
        print(f"  {cname}: Mean 5-Fold AUC={np.mean(f_aucs):.4f} | Pooled Non-Face AUC={nf_auc:.4f} | Pooled All AUC={all_auc:.4f}")
