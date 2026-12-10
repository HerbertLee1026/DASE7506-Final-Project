"""Read-only progress check, using system Python without opening an NPU context."""
import json
from pathlib import Path
from datetime import datetime,timezone

root=Path(__file__).resolve().parent
jobs=[]
for path in sorted((root/"runs").glob("*/meta.json")):
    m=json.loads(path.read_text());jobs.append(m)
    if m["status"]!="passed":
        def count(file):
            p=path.parent/file
            return sum(1 for _ in p.open()) if p.exists() else 0
        print(m["id"],m["status"],"updates",count("steps.jsonl"),"generated batches",count("contexts.jsonl"),
              "evaluated",count("predictions.jsonl"),"age_s",int((datetime.now(timezone.utc)-datetime.fromisoformat(m["start"])).total_seconds()))
        if m.get("error"): print(m["error"][-700:])
print("passed",len([m for m in jobs if m["status"]=="passed"]),"measured job hours",round(sum(m.get("elapsed",0) for m in jobs)/3600,3))
for m in jobs[-2:]:
    p=root/"runs"/m["id"]/"result.json"
    if p.is_file():
        r=json.loads(p.read_text())
        print(m["id"],r.get("evaluation",r.get("validation")))
