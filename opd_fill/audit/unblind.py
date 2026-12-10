"""Map blind labels back to systems and cross them with the two frozen scorers."""
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
P5 = HERE.parents[1] / "OPD_Phase5"
SYSTEMS = ["E0-0-42", "E6-384-42", "E2-0-42"]

key = json.loads((HERE / "key.json").read_text())
blind = {k: v for k, v in json.loads((HERE / "labels_blind.json").read_text()).items() if not k.startswith("_")}
assert set(blind) == set(key) and len(key) == 40

scores = {}
for name, split in (("gsm8k_dev", None), ("svamp", "new")):
    ds = "GSM8K_dev" if name == "gsm8k_dev" else "SVAMP_new"
    for line in gzip.open(P5 / "predictions" / f"{name}.jsonl.gz", "rt"):
        r = json.loads(line)
        if r["instance"] in SYSTEMS and (split is None or r.get("split") == split):
            scores[(ds, str(r["id"]), r["instance"])] = r["scores"]

labels, table = [], {}
for item, letters in key.items():
    ds, qid = item.split(":", 1)
    for letter, system in letters.items():
        f, v = blind[item][letter]
        s = scores[(ds, qid, system)]
        labels.append({"dataset": ds, "id": qid, "system": system, "final_equals_gold": f, "steps_valid": v,
                       "gsm_original": int(s["gsm_original"]["correct"]), "explicit": int(s["explicit"]["correct"])})

for ds in ("GSM8K_dev", "SVAMP_new"):
    for system in SYSTEMS:
        rows = [r for r in labels if r["dataset"] == ds and r["system"] == system]
        F = sum(r["final_equals_gold"] for r in rows)
        sup = sum(r["final_equals_gold"] and r["steps_valid"] for r in rows)
        expl = [r for r in rows if r["explicit"]]
        orig = [r for r in rows if r["gsm_original"]]
        table[f"{ds}|{system}"] = {
            "n": len(rows), "final_equals_gold": F, "supported": sup, "final_right_steps_invalid": F - sup,
            "explicit_correct": len(expl), "explicit_correct_supported": sum(r["steps_valid"] for r in expl),
            "original_correct": len(orig), "original_correct_supported": sum(r["steps_valid"] for r in orig),
            "final_right_but_explicit_wrong": sum(r["final_equals_gold"] and not r["explicit"] for r in rows),
            "explicit_right_but_final_wrong": sum(r["explicit"] and not r["final_equals_gold"] for r in rows),
        }

(HERE / "labels.json").write_text(json.dumps(labels, indent=1))
(HERE / "audit_summary.json").write_text(json.dumps(table, indent=1))
print(json.dumps(table, indent=1))
