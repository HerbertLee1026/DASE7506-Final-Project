"""Question-paired intervals for the CUDA fill-in, using the Phase 5 bootstrap."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = ("42", "123", "2026")


def load(dataset, instance):
    name = {"MATH": "math", "SVAMP_seen": "svamp_seen", "SVAMP_new": "svamp_new"}[dataset]
    path = ROOT / "out" / f"{name}_{instance}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if dataset == "MATH":
        order = [r["id"] for r in json.loads((ROOT / "math_lock.json").read_text())["items"]]
    else:
        key = dataset
        order = json.loads((ROOT / "order.json").read_text())[key]
    by = {r["id"]: r for r in rows}
    if list(by) != order and set(by) != set(order):
        raise SystemExit(f"{path} has {len(by)} ids, expected {len(order)}")
    missing = [i for i in order if i not in by]
    if missing:
        raise SystemExit(f"{path} missing {len(missing)}")
    return [by[i] for i in order]


def column(rows, scorer):
    return np.array([int(r["scores"][scorer]["correct"]) for r in rows], dtype=int)


def interval(left_stack, right):
    """left_stack is (seeds, items). right is (items,) shared, or (seeds, items)."""
    if right.ndim == 1:
        gains = left_stack - right
    else:
        gains = left_stack - right
    d = gains.mean(axis=0)
    boot = np.random.default_rng(731908).integers(len(d), size=(4000, len(d)))
    ci = np.quantile(100 * d[boot].mean(axis=1), [0.025, 0.975])
    nets = gains.sum(axis=1)
    return {
        "left_correct": [int(x) for x in left_stack.sum(axis=1)],
        "right_correct": int(right.sum()) if right.ndim == 1 else [int(x) for x in right.sum(axis=1)],
        "nets": [int(x) for x in nets],
        "delta_pp": float(100 * d.mean()),
        "ci": [float(ci[0]), float(ci[1])],
    }


def main():
    out = ROOT / "out"
    report = {}
    math_e6 = np.stack([column(load("MATH", f"E6-384-{s}"), "explicit") for s in SEEDS])
    math_e0 = column(load("MATH", "E0-0-42"), "explicit")
    math_e1 = column(load("MATH", "E1-0-42"), "explicit")
    report["math_explicit"] = {
        "E6_minus_E0": interval(math_e6, math_e0),
        "E6_minus_E1": interval(math_e6, math_e1),
    }
    math_e6_o = np.stack([column(load("MATH", f"E6-384-{s}"), "gsm_original") for s in SEEDS])
    math_e0_o = column(load("MATH", "E0-0-42"), "gsm_original")
    math_e1_o = column(load("MATH", "E1-0-42"), "gsm_original")
    report["math_original"] = {
        "E6_minus_E0": interval(math_e6_o, math_e0_o),
        "E6_minus_E1": interval(math_e6_o, math_e1_o),
    }
    e2_paths = [out / f"math_E2-0-{s}.jsonl" for s in SEEDS]
    if all(p.exists() and sum(1 for line in p.read_text().splitlines() if line.strip()) == 200 for p in e2_paths):
        e2_e = np.stack([column(load("MATH", f"E2-0-{s}"), "explicit") for s in SEEDS])
        e2_o = np.stack([column(load("MATH", f"E2-0-{s}"), "gsm_original") for s in SEEDS])
        report["math_explicit"]["E6_minus_E2"] = interval(math_e6, e2_e)
        report["math_original"]["E6_minus_E2"] = interval(math_e6_o, e2_o)
        report["math_explicit"]["E2_minus_E0"] = interval(e2_e, math_e0)
        report["math_original"]["E2_minus_E0"] = interval(e2_o, math_e0_o)
        both = ((e2_o == 1) & (e2_e == 1)).sum(axis=1)
        orig_only = ((e2_o == 1) & (e2_e == 0)).sum(axis=1)
        expl_only = ((e2_o == 0) & (e2_e == 1)).sum(axis=1)
        report["e2_split"] = {
            "both": [int(x) for x in both],
            "orig_only": [int(x) for x in orig_only],
            "expl_only": [int(x) for x in expl_only],
        }
    for split in ("SVAMP_seen", "SVAMP_new"):
        e1 = {scorer: column(load(split, "E1-0-42"), scorer) for scorer in ("gsm_original", "explicit")}
        report[split] = {scorer: int(e1[scorer].sum()) for scorer in e1}
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
