import json
import math
import random
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata

cfg = yaml.safe_load(open("configs/config.yaml"))
fusion_cfg = cfg["fusion"]
heads = json.load(open("configs/agent_lr_heads.json"))

split_df = pd.read_csv("eval_data/split_assignment.csv")
tune_df = split_df[split_df["split"] == "tune"].copy()
tune_paths = set(tune_df["filepath"].tolist())
assert len(tune_paths) == 154

t_cache = pd.read_csv("diagnostics/tune_temporal_fallback_cache.csv")
v_feat = pd.read_csv("diagnostics/tune_visual_features.csv").set_index("filepath")
u_feat = pd.read_csv("diagnostics/tune_universal_features.csv").set_index("filepath")

# Need visual face_coverage from results_cutoff_015 / tune_new43_015 (tune only!)
df_111 = pd.read_csv("eval_results/results_cutoff_015.csv")
df_111 = df_111[df_111["path"].isin(tune_paths)]
df_43 = pd.read_csv("eval_results/tune_new43_015.csv")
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
    assert p in tune_paths
    profile = r["weight_profile"]
    if profile == "no_face":
        raw_w = no_face_w
    elif profile == "no_audio":
        raw_w = no_audio_w
    else:
        raw_w = base_weights

    skipped_str = str(r["skipped_agents"])
    # Visual
    if p in v_feat.index and '"visual"' not in skipped_str:
        vf = v_feat.loc[p]
        v_score = 0.50 * float(vf["effnet_mean"]) + 0.35 * float(vf["xcep_mean"]) + 0.15 * float(vf["clip_mean"])
        cov = float(orig_tune.loc[p, "meta__visual__face_coverage"])
        agr = float(np.clip(1.0 - float(np.std([vf["effnet_mean"], vf["xcep_mean"], vf["clip_mean"]])), 0.0, 1.0))
        v_conf = float(np.clip(cov * 0.5 + agr * 0.5, 0.0, 1.0))
        v_active = True
    else:
        v_score, v_conf, v_active = 0.5, 0.0, False

    # Universal (LR head)
    uf = u_feat.loc[p]
    u_vec = np.array([uf["clip_score"], uf["fft_score"], uf["cnn_score"]], dtype=float)
    logit = float(np.clip(u_vec @ u_w + u_b, -30.0, 30.0))
    u_score = float(1.0 / (1.0 + math.exp(-logit)))
    u_conf = float(r["conf__universal"])

    # Temporal (flow-only fallback)
    t_score = float(r["score_flow_only"])
    t_conf = float(r["conf_flow_only"])

    # Frequency & Audio
    f_score, f_conf = float(r["score__frequency"]), float(r["conf__frequency"])
    a_score, a_conf = float(r["score__audio"]), float(r["conf__audio"])

    agents = {
        "visual": (v_score, v_conf, v_active),
        "temporal": (t_score, t_conf, not bool(r["skipped"])),
        "frequency": (f_score, f_conf, '"frequency"' not in skipped_str),
        "audio": (a_score, a_conf, '"audio"' not in skipped_str),
        "universal": (u_score, u_conf, True),
    }

    w_conf = {}
    for ag, (sc, cf, act) in agents.items():
        if act and raw_w.get(ag, 0.0) > 0.0:
            w_conf[ag] = raw_w[ag] * max(cf, 0.10)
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
out_df.to_csv("diagnostics/tune_current_fused_scores.csv", index=False)

reals = out_df[out_df["label"] == "real"]["score"]
fakes = out_df[out_df["label"] == "fake"]["score"]
print("Tune-set (N=154) current fused scores saved to diagnostics/tune_current_fused_scores.csv")
print("Real (N=32):", reals.describe().to_dict())
print("Fake (N=122):", fakes.describe().to_dict())
y = (out_df["label"] == "fake").astype(int).values
s = out_df["score"].values
n1, n0 = (y==1).sum(), (y==0).sum()
r = rankdata(s)
print("Full Tune Fused ROC-AUC:", (r[y==1].sum() - n1*(n1+1)/2)/(n0*n1))
