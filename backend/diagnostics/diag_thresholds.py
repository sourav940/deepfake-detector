import pandas as pd

df = pd.read_csv("eval_results/results.csv")
reals = df[df["label"] == "real"]["score"]
fakes = df[df["label"] == "fake"]["score"]

def eval_thresholds(real_thr, fake_thr):
    real_preds = ["REAL" if s < real_thr else ("FAKE" if s >= fake_thr else "SUSPICIOUS") for s in reals]
    fake_preds = ["REAL" if s < real_thr else ("FAKE" if s >= fake_thr else "SUSPICIOUS") for s in fakes]
    
    r_c = pd.Series(real_preds).value_counts().to_dict()
    f_c = pd.Series(fake_preds).value_counts().to_dict()
    
    tp = f_c.get("FAKE", 0) + (1 if real_thr == fake_thr else 0) * f_c.get("SUSPICIOUS", 0)
    fp = r_c.get("FAKE", 0) + (1 if real_thr == fake_thr else 0) * r_c.get("SUSPICIOUS", 0)
    tn = r_c.get("REAL", 0)
    fn = f_c.get("REAL", 0)
    
    acc = (tn + f_c.get("FAKE", 0)) / len(df)
    non_real_acc = (tn + f_c.get("FAKE", 0) + f_c.get("SUSPICIOUS", 0)) / len(df)
    tpr = (f_c.get("FAKE", 0) + f_c.get("SUSPICIOUS", 0)) / len(fakes)
    fpr = (r_c.get("FAKE", 0) + r_c.get("SUSPICIOUS", 0)) / len(reals)
    
    print(f"Thresholds: real < {real_thr:.4f}, fake >= {fake_thr:.4f}")
    print(f"  Real (N={len(reals)}): REAL={r_c.get('REAL',0)}, SUSP={r_c.get('SUSPICIOUS',0)}, FAKE={r_c.get('FAKE',0)}")
    print(f"  Fake (N={len(fakes)}): REAL={f_c.get('REAL',0)}, SUSP={f_c.get('SUSPICIOUS',0)}, FAKE={f_c.get('FAKE',0)}")
    print(f"  Strict Accuracy (REAL vs FAKE): {acc*100:.1f}%")
    print(f"  Non-real Detection (Recall on Fakes): {tpr*100:.1f}%")
    print(f"  False Positive Rate on Reals: {fpr*100:.1f}%\n")

print("=== EVALUATION OF DECISION THRESHOLDS ===")
eval_thresholds(0.35, 0.65)        # Current baseline in config.yaml
eval_thresholds(0.2659, 0.2659)    # Exact Youden optimal single threshold
eval_thresholds(0.20, 0.30)        # Symmetric around ~0.25
eval_thresholds(0.22, 0.27)        # Tight uncertainty band
eval_thresholds(0.18, 0.27)        # Wider uncertainty band
eval_thresholds(0.2659, 0.35)      # Only adjust real_threshold
