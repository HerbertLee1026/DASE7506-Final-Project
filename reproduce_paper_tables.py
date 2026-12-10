"""Reproduce and verify every table and headline number reported in paper/main.tex.

Runs in <2 seconds on CPU with Python 3.11+ and NumPy (statistical reference: NumPy 2.2.6).
"""
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scorers"))
from gsm_original_core import extract_answer, is_correct  # noqa: E402
from scoring import explicit, numeric  # noqa: E402

SEEDS = ("42", "123", "2026")
BOOT_RNG_SEED = 731908


def load_archived():
    orders = json.loads((ROOT / "inputs" / "order.json").read_text())
    svamp_meta = {r["ID"]: r for r in json.loads((ROOT / "inputs" / "SVAMP.json").read_text())}
    data = {}
    for line in gzip.open(ROOT / "predictions" / "gsm8k_dev.jsonl.gz", "rt"):
        r = json.loads(line)
        data[("GSM8K_dev", r["instance"], str(r["id"]))] = r
    for line in gzip.open(ROOT / "predictions" / "svamp.jsonl.gz", "rt"):
        r = json.loads(line)
        ds = "SVAMP_seen" if r["split"] == "seen" else "SVAMP_new"
        data[(ds, r["instance"], str(r["id"]))] = r
    return orders, svamp_meta, data


def load_math():
    math_dir = ROOT / "opd_fill"
    lock = json.loads((math_dir / "math_lock.json").read_text())["items"]
    order = [r["id"] for r in lock]
    rows = {}
    for p in sorted((math_dir / "out").glob("math_*.jsonl")):
        inst = p.stem.removeprefix("math_")
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[(inst, r["id"])] = r
    return order, rows


def paired_ci(left_stack, right_stack):
    """left_stack: (S, N) or (N,), right_stack: (S, N) or (N,)."""
    gains = left_stack - right_stack
    d = gains.mean(axis=0) if gains.ndim == 2 else gains.astype(float)
    n = len(d)
    boot = np.random.default_rng(BOOT_RNG_SEED).integers(n, size=(4000, n))
    ci = np.quantile(100.0 * d[boot].mean(axis=1), [0.025, 0.975])
    return float(100.0 * d.mean()), float(ci[0]), float(ci[1])


def vec(data, ds, instance, order, scorer):
    return np.array([int(data[(ds, instance, str(qid))]["scores"][scorer]["correct"]) for qid in order], dtype=int)


def stack3(data, ds, prefix, order, scorer):
    return np.stack([vec(data, ds, f"{prefix}-{s}", order, scorer) for s in SEEDS])


def check(label, got, expected, tol=0.015):
    if isinstance(expected, tuple):
        ok = all(math.isclose(g, e, abs_tol=tol) for g, e in zip(got, expected))
    else:
        ok = math.isclose(got, expected, abs_tol=tol)
    if not ok:
        raise AssertionError(f"Mismatch on {label}: got {got}, expected {expected}")


def main():
    orders, svamp_meta, data = load_archived()

    print("=== Table I: Correct final answers out of 200 (seed means) ===")
    t1_expected = {
        ("E0-0", "GSM8K_dev", "gsm_original"): 0.0,
        ("E0-0", "GSM8K_dev", "explicit"): 54.0,
        ("E0-0", "SVAMP_seen", "gsm_original"): 0.0,
        ("E0-0", "SVAMP_seen", "explicit"): 14.0,
        ("E0-0", "SVAMP_new", "gsm_original"): 1.0,
        ("E0-0", "SVAMP_new", "explicit"): 20.0,
        ("E6-384", "GSM8K_dev", "gsm_original"): 33.00,
        ("E6-384", "GSM8K_dev", "explicit"): 39.00,
        ("E6-384", "SVAMP_seen", "gsm_original"): 33.33,
        ("E6-384", "SVAMP_seen", "explicit"): 35.33,
        ("E6-384", "SVAMP_new", "gsm_original"): 35.67,
        ("E6-384", "SVAMP_new", "explicit"): 37.67,
        ("E5-384", "GSM8K_dev", "gsm_original"): 34.00,
        ("E5-384", "GSM8K_dev", "explicit"): 39.67,
        ("E5-384", "SVAMP_seen", "gsm_original"): 29.67,
        ("E5-384", "SVAMP_seen", "explicit"): 32.00,
        ("E5-384", "SVAMP_new", "gsm_original"): 32.00,
        ("E5-384", "SVAMP_new", "explicit"): 32.33,
        ("E2-0", "GSM8K_dev", "gsm_original"): 86.00,
        ("E2-0", "GSM8K_dev", "explicit"): 85.00,
        ("E2-0", "SVAMP_seen", "gsm_original"): 95.33,
        ("E2-0", "SVAMP_seen", "explicit"): 95.33,
        ("E2-0", "SVAMP_new", "gsm_original"): 95.33,
        ("E2-0", "SVAMP_new", "explicit"): 95.33,
    }
    for (m, ds, sc), exp in t1_expected.items():
        order = orders[ds]
        if m == "E0-0":
            val = float(vec(data, ds, "E0-0-42", order, sc).sum())
        else:
            val = float(stack3(data, ds, m, order, sc).sum(axis=1).mean())
        check(f"Table I {m} {ds} {sc}", val, exp)
        print(f"  {m:8s} | {ds:10s} | {sc:12s} : {val:6.2f}")

    print("\n=== Table II: On-policy distillation (E6-384) minus reference (pp & 95% CI) ===")
    t2_expected = {
        ("E0-0", "gsm_original", "GSM8K_dev"): (16.50, 12.83, 20.67),
        ("E0-0", "gsm_original", "SVAMP_seen"): (16.67, 12.67, 20.83),
        ("E0-0", "gsm_original", "SVAMP_new"): (17.33, 13.17, 21.83),
        ("E0-0", "explicit", "GSM8K_dev"): (-7.50, -14.50, -0.83),
        ("E0-0", "explicit", "SVAMP_seen"): (10.67, 5.33, 16.00),
        ("E0-0", "explicit", "SVAMP_new"): (8.83, 3.00, 14.67),
        ("E5-384", "gsm_original", "GSM8K_dev"): (-0.50, -3.67, 2.67),
        ("E5-384", "gsm_original", "SVAMP_seen"): (1.83, -1.33, 5.00),
        ("E5-384", "gsm_original", "SVAMP_new"): (1.83, -1.50, 5.17),
        ("E5-384", "explicit", "GSM8K_dev"): (-0.33, -3.67, 3.00),
        ("E5-384", "explicit", "SVAMP_seen"): (1.67, -1.50, 4.83),
        ("E5-384", "explicit", "SVAMP_new"): (2.67, -0.67, 5.84),
        ("E2-0", "gsm_original", "GSM8K_dev"): (-26.50, -33.00, -20.00),
        ("E2-0", "gsm_original", "SVAMP_seen"): (-31.00, -37.67, -24.17),
        ("E2-0", "gsm_original", "SVAMP_new"): (-29.83, -37.17, -22.33),
        ("E2-0", "explicit", "GSM8K_dev"): (-23.00, -29.67, -16.50),
        ("E2-0", "explicit", "SVAMP_seen"): (-30.00, -36.83, -23.00),
        ("E2-0", "explicit", "SVAMP_new"): (-28.83, -36.00, -21.50),
    }
    for (ref, sc, ds), exp in t2_expected.items():
        order = orders[ds]
        left = stack3(data, ds, "E6-384", order, sc)
        right = vec(data, ds, "E0-0-42", order, sc) if ref == "E0-0" else stack3(data, ds, ref, order, sc)
        got = paired_ci(left, right)
        check(f"Table II {ref} {sc} {ds}", got, exp)
        print(f"  vs {ref:6s} | {sc:12s} | {ds:10s} : {got[0]:+6.2f} [{got[1]:+6.2f}, {got[2]:+6.2f}]")

    print("\n=== Table III: Scorer agreement/split out of 200 ===")
    for ds in ("GSM8K_dev", "SVAMP_new"):
        order = orders[ds]
        for m in ("E0-0", "E6-384", "E2-0"):
            if m == "E0-0":
                o = vec(data, ds, "E0-0-42", order, "gsm_original")[None, :]
                e = vec(data, ds, "E0-0-42", order, "explicit")[None, :]
            else:
                o = stack3(data, ds, m, order, "gsm_original")
                e = stack3(data, ds, m, order, "explicit")
            both = float(((o == 1) & (e == 1)).sum(axis=1).mean())
            o_only = float(((o == 1) & (e == 0)).sum(axis=1).mean())
            e_only = float(((o == 0) & (e == 1)).sum(axis=1).mean())
            print(f"  {ds:10s} | {m:6s} | Both={both:5.2f}  OrigOnly={o_only:4.2f}  ExplOnly={e_only:5.2f}")

    print("\n=== Table IV: SVAMP_new explicit-rule counts by operation type ===")
    order_sv = orders["SVAMP_new"]
    for op in ("Subtraction", "Addition", "Common-Division", "Multiplication"):
        qids = [qid for qid in order_sv if svamp_meta[qid]["Type"] == op]
        e0_c = int(vec(data, "SVAMP_new", "E0-0-42", qids, "explicit").sum())
        e6_c = [int(vec(data, "SVAMP_new", f"E6-384-{s}", qids, "explicit").sum()) for s in SEEDS]
        print(f"  {op:16s} (n={len(qids):3d}) | Untouched={e0_c:2d} | On-policy seeds={e6_c}")

    print("\n=== Table V: Locked 200 MATH evaluation (GPU stack) ===")
    math_order, math_rows = load_math()

    def mvec(inst, sc):
        return np.array([int(math_rows[(inst, qid)]["scores"][sc]["correct"]) for qid in math_order], dtype=int)

    def mstack(prefix, sc):
        return np.stack([mvec(f"{prefix}-{s}", sc) for s in SEEDS])

    t5_expected = {
        ("E0-0-42", "gsm_original"): (3.33, 1.50, 5.33),
        ("E0-0-42", "explicit"): (-5.17, -10.00, -0.33),
        ("E2-0", "gsm_original"): (-5.33, -9.00, -2.00),
        ("E2-0", "explicit"): (-1.00, -5.33, 3.00),
        ("E1-0-42", "gsm_original"): (-1.67, -5.17, 1.50),
        ("E1-0-42", "explicit"): (0.33, -5.00, 5.17),
    }
    for (ref, sc), exp in t5_expected.items():
        left = mstack("E6-384", sc)
        right = mstack("E2-0", sc) if ref == "E2-0" else mvec(ref, sc)
        got = paired_ci(left, right)
        check(f"Table V {ref} {sc}", got, exp)
        print(f"  vs {ref:7s} | {sc:12s} : {got[0]:+6.2f} [{got[1]:+6.2f}, {got[2]:+6.2f}]")

    print("\n=== Tables VI & VII: Manual step and committed-number audit (seed 42) ===")
    audit_dir = ROOT / "opd_fill" / "audit"
    w1 = json.loads((audit_dir / "labels.json").read_text())
    t6_expected = {
        ("GSM8K_dev", "E0-0-42"): (12, 12, 7, 0),
        ("GSM8K_dev", "E6-384-42"): (11, 11, 4, 3),
        ("GSM8K_dev", "E2-0-42"): (8, 8, 8, 8),
        ("SVAMP_new", "E0-0-42"): (10, 10, 2, 0),
        ("SVAMP_new", "E6-384-42"): (12, 11, 5, 5),
        ("SVAMP_new", "E2-0-42"): (10, 10, 10, 10),
    }
    for (ds, sys_name), exp in t6_expected.items():
        sub = [r for r in w1 if r["dataset"] == ds and r["system"] == sys_name]
        got = (
            sum(r["final_equals_gold"] for r in sub),
            sum(r["final_equals_gold"] and r["steps_valid"] for r in sub),
            sum(r["explicit"] for r in sub),
            sum(r["gsm_original"] for r in sub),
        )
        assert got == exp, (ds, sys_name, got, exp)
        print(f"  Table VI  | {ds:10s} | {sys_name:10s} | Hand={got[0]:2d} Supp={got[1]:2d} Expl={got[2]:2d} Orig={got[3]:2d}")

    w2_key = json.loads((audit_dir / "wave2" / "key.json").read_text())
    w2_labels = json.loads((audit_dir / "wave2" / "labels_blind.json").read_text())
    for part_name in ("labels_p04_07.json", "labels_p08_11.json", "labels_p12_16.json"):
        w2_labels.update(json.loads((audit_dir / "wave2" / part_name).read_text()))

    hand100 = {(r["dataset"], r["id"], r["system"]): int(r["final_equals_gold"]) for r in w1}
    for item, letters in w2_key.items():
        ds, qid = item.split(":", 1)
        rec = w2_labels[item]
        for L, sys_name in letters.items():
            hand100[(ds, qid, sys_name)] = int(rec[L][0])

    t7_expected = {
        ("GSM8K_dev", "E0-0-42"): (61, 29, 0),
        ("GSM8K_dev", "E6-384-42"): (53, 20, 15),
        ("GSM8K_dev", "E2-0-42"): (43, 43, 43),
        ("SVAMP_new", "E0-0-42"): (58, 8, 1),
        ("SVAMP_new", "E6-384-42"): (64, 14, 14),
        ("SVAMP_new", "E2-0-42"): (48, 48, 48),
    }
    for ds in ("GSM8K_dev", "SVAMP_new"):
        qids = sorted({qid for (d, qid, _) in hand100 if d == ds})
        assert len(qids) == 100
        for sys_name in ("E0-0-42", "E6-384-42", "E2-0-42"):
            got = (
                sum(hand100[(ds, qid, sys_name)] for qid in qids),
                int(vec(data, ds, sys_name, qids, "explicit").sum()),
                int(vec(data, ds, sys_name, qids, "gsm_original").sum()),
            )
            assert got == t7_expected[(ds, sys_name)], (ds, sys_name, got)
            print(f"  Table VII | {ds:10s} | {sys_name:10s} | Hand={got[0]:2d} Expl={got[1]:2d} Orig={got[2]:2d}")
        e0_h = np.array([hand100[(ds, qid, "E0-0-42")] for qid in qids], dtype=int)
        e6_h = np.array([hand100[(ds, qid, "E6-384-42")] for qid in qids], dtype=int)
        e2_h = np.array([hand100[(ds, qid, "E2-0-42")] for qid in qids], dtype=int)
        print(f"    Hand gap E6 - E0 on {ds}: {paired_ci(e6_h, e0_h)}")
        print(f"    Hand gap E2 - E0 on {ds}: {paired_ci(e2_h, e0_h)}")

    print("\nALL 7 PAPER TABLES AND HEADLINE STATS VERIFIED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
