import os
import sys
import json
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.pipeline import DeepfakePipeline

p = DeepfakePipeline()
out = p.run("eval_data/fake/sdfvd/vs1.mp4")

print("\n=== FINAL TEST FOR vs1.mp4 ===")
print(f"File: {out['file']}")
print(f"Verdict: {out['verdict']}")
print(f"Score: {out['score']}")
print(f"Confidence: {out['confidence']} ({out['confidence_level']})")
print(f"Weight profile: {out['weight_profile']}")
print(f"Active agents: {out['active_agents']}")
print(f"Skipped agents: {out['skipped_agents']}")
print(f"Flags: {out['flags']}")
print("\nPer-Agent Scores:")
for ag, s in out["agent_scores"].items():
    c = out["agent_confidences"].get(ag, "N/A")
    w = out["effective_weights"].get(ag, "N/A")
    print(f"  {ag:10s} : score = {s:.4f} | conf = {c} | eff_weight = {w}")

print("\nAgent Metadata for Visual:")
print(json.dumps(out.get("agent_metadata", {}).get("visual", {}), indent=2))
