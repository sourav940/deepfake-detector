import re
from pathlib import Path

reports = [
    ("0.20 (Current)", "eval_results/report_cutoff_020.md"),
    ("0.15", "eval_results/report_cutoff_015.md"),
    ("0.10", "eval_results/report_cutoff_010.md"),
    ("0.05", "eval_results/report_cutoff_005.md"),
    ("0.05 (1-face)", "eval_results/report_cutoff_005_1face.md"),
]

print("| Variant (Cutoff) | Visual ROC-AUC | Visual Status | Overall Fused AUC | SDFVD-clean AUC | Visual Skip % (Count) |")
print("|---|---|---|---|---|---|")

for name, rpath in reports:
    p = Path(rpath)
    if not p.exists():
        p = Path("backend") / rpath
    content = p.read_text(encoding="utf-8")
    
    # Visual AUC
    v_auc = "N/A"
    v_status = "N/A"
    for line in content.splitlines():
        if "| **visual** |" in line:
            parts = [x.strip() for x in line.split("|") if x.strip()]
            # ['**visual**', '53', '101', '0.4995', '0.4998', '**0.5292**', 'Normal']
            v_auc = parts[5].replace("*", "")
            v_status = parts[6]
            break
            
    # Overall Fused AUC
    f_auc = "N/A"
    for line in content.splitlines():
        if "**Fused Overall ROC-AUC:**" in line:
            # **Fused Overall ROC-AUC:** **`0.6390`**
            m = re.search(r"`([^`]+)`", line)
            if m:
                f_auc = m.group(1)
            break
            
    # SDFVD-clean AUC
    s_auc = "N/A"
    for line in content.splitlines():
        if "**Within-Source ROC-AUC:**" in line:
            m = re.search(r"`([^`]+)`", line)
            if m:
                s_auc = m.group(1)
            break
            
    # Skipped
    sk_cnt = "N/A"
    sk_pct = "N/A"
    for line in content.splitlines():
        if "| visual |" in line:
            parts = [x.strip() for x in line.split("|") if x.strip()]
            # ['visual', '84', '45.5%']
            sk_cnt = parts[1]
            act_p = float(parts[2].replace("%", ""))
            sk_pct = f"{100.0 - act_p:.1f}%"
            break
            
    print(f"| **{name}** | **{v_auc}** | {v_status} | **{f_auc}** | **{s_auc}** | {sk_pct} ({sk_cnt}/154) |")
