import json

path = r"C:\Users\HP\.gemini\antigravity\brain\414a938f-d744-4771-b665-4dc13b3d2d80\.system_generated\logs\transcript_full.jsonl"
with open(path, "r", encoding="utf-8") as f:
    for line in f:
        if '"step_index":1521' in line:
            obj = json.loads(line)
            print("=== USER PROMPT ===")
            print(obj.get("content"))
            break
