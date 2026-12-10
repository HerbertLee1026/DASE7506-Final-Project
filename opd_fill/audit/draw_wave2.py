"""Draw a second audit sample from the items left after the locked 20.

The first 20 per set stay as drawn. This draw was requested after those 20 had
been labeled, so it is a follow-up sample, not part of the original lock.
"""
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P5 = ROOT / "OPD_Phase5"
OUT = Path(__file__).resolve().parent / "wave2"
SYSTEMS = ["E0-0-42", "E6-384-42", "E2-0-42"]
EXTRA = 80

order = json.loads((P5 / "inputs" / "order.json").read_text())
first = json.loads((ROOT / "paper" / "audit_sample.json").read_text())
svamp = {r["ID"]: r for r in json.loads((P5 / "inputs" / "SVAMP.json").read_text())}
rng = np.random.default_rng(20261211)


def remaining(dataset, locked_ids):
    locked = {str(i) for i in locked_ids}
    ids = [str(i) for i in order[dataset] if str(i) not in locked]
    if len(ids) != 200 - len(locked):
        raise SystemExit(f"{dataset} remaining {len(ids)}")
    take = rng.choice(len(ids), size=EXTRA, replace=False)
    return [ids[int(i)] for i in take]


drawn = {
    "rng": "numpy.default_rng(20261211)",
    "numpy": np.__version__,
    "draw": "80 indices without replacement from the complement of audit_sample.json, GSM8K_dev then SVAMP_new",
    "note": "Drawn after the first 20 per set had been labeled.",
    "GSM8K_dev": remaining("GSM8K_dev", first["GSM8K_dev"]),
    "SVAMP_new": remaining("SVAMP_new", first["SVAMP_new"]),
}
OUT.mkdir(exist_ok=True)
(OUT / "lock.json").write_text(json.dumps(drawn, indent=1))


def load(path, split=None):
    by = {}
    for line in gzip.open(path, "rt"):
        r = json.loads(line)
        if r["instance"] in SYSTEMS and (split is None or r.get("split") == split):
            by[(r["instance"], str(r["id"]))] = r
    return by


gsm = load(P5 / "predictions" / "gsm8k_dev.jsonl.gz")
sv = load(P5 / "predictions" / "svamp.jsonl.gz", "new")
blind_rng = np.random.default_rng(2026121102)
key = {}
part = 0
handle = None
n_in_part = 0
for ds, table in (("GSM8K_dev", gsm), ("SVAMP_new", sv)):
    for qid in drawn[ds]:
        if n_in_part == 0:
            part += 1
            if handle:
                handle.close()
            handle = (OUT / f"part{part:02d}.md").open("w")
        recs = [table[(s, qid)] for s in SYSTEMS]
        perm = blind_rng.permutation(3)
        letters = {"ABC"[slot]: SYSTEMS[int(idx)] for slot, idx in enumerate(perm)}
        key[f"{ds}:{qid}"] = letters
        if ds == "GSM8K_dev":
            question, gold = recs[0]["question"], recs[0]["gold_raw"]
        else:
            s = svamp[qid]
            question = s["Body"].strip() + "\n" + s["Question"].strip()
            gold = f"{s['Equation']} = {s['Answer']}"
        by_system = dict(zip(SYSTEMS, recs))
        handle.write(f"\n\n######## {ds}:{qid}\nQ: {question}\nGOLD: {gold}\n")
        for letter in "ABC":
            handle.write(f"\n--- {letter} ---\n{by_system[letters[letter]]['text'].strip()}\n")
        n_in_part += 1
        if n_in_part == 10:
            n_in_part = 0
if handle:
    handle.close()
(OUT / "key.json").write_text(json.dumps(key, indent=1))
print("parts", part, "items", len(key), "numpy", np.__version__)
