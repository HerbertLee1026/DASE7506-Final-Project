"""Write the frozen audit sample with system names hidden behind per-item random letters."""
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P5 = ROOT / "OPD_Phase5"
OUT = Path(__file__).resolve().parent
SYSTEMS = ["E0-0-42", "E6-384-42", "E2-0-42"]

sample = json.loads((ROOT / "paper" / "audit_sample.json").read_text())
svamp = {r["ID"]: r for r in json.loads((P5 / "inputs" / "SVAMP.json").read_text())}


def rows(path, split=None):
    by = {}
    for line in gzip.open(path, "rt"):
        r = json.loads(line)
        if r["instance"] in SYSTEMS and (split is None or r.get("split") == split):
            by[(r["instance"], str(r["id"]))] = r
    return by


gsm = rows(P5 / "predictions" / "gsm8k_dev.jsonl.gz")
sv = rows(P5 / "predictions" / "svamp.jsonl.gz", "new")
rng = np.random.default_rng(7506)
key, items = {}, []
for ds, ids, table in (("GSM8K_dev", sample["GSM8K_dev"], gsm), ("SVAMP_new", sample["SVAMP_new"], sv)):
    for qid in ids:
        qid = str(qid)
        recs = [table[(s, qid)] for s in SYSTEMS]
        perm = rng.permutation(3)
        letters = {}
        for slot, idx in enumerate(perm):
            letters["ABC"[slot]] = SYSTEMS[idx]
        key[f"{ds}:{qid}"] = letters
        if ds == "GSM8K_dev":
            question, gold = recs[0]["question"], recs[0]["gold_raw"]
        else:
            s = svamp[qid]
            question = s["Body"].strip() + "\n" + s["Question"].strip()
            gold = f"{s['Equation']} = {s['Answer']}"
        by_system = dict(zip(SYSTEMS, recs))
        items.append({
            "item": f"{ds}:{qid}", "question": question, "gold": gold,
            "traces": {L: by_system[s]["text"] for L, s in letters.items()},
        })

(OUT / "key.json").write_text(json.dumps(key, indent=1))
with (OUT / "blind.md").open("w") as f:
    for it in items:
        f.write(f"\n\n######## {it['item']}\nQ: {it['question']}\nGOLD: {it['gold']}\n")
        for L in "ABC":
            f.write(f"\n--- {L} ---\n{it['traces'][L].strip()}\n")
print(len(items), "items")
