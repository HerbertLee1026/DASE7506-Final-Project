"""Fill the unmeasured MATH and teacher-SVAMP cells. No training, no GSM8K holdout.

The item list is frozen with numpy.random.default_rng(42) before any MATH generation.
Decoding matches the locked protocol: greedy, 512 new tokens, left padding, BF16 eager,
the same system prompt, and the same two scorers.
"""
import argparse, hashlib, json, os, re, sys, time
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scorers"))
from gsm_original_core import INVALID_ANS, extract_answer, is_correct
from scoring import explicit, numeric

PROMPT = "Solve the math problem step by step. End with a separate line in the form #### <number>."
EOS = [151645, 151643]
PAD = 151643
PLAIN = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\Z")
BOX = re.compile(r"\\boxed\s*\{")
STUDENT_SHA = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
TEACHER_SHA = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
ADAPTER_SHA = {
    "E6-384-42": "7db521c01fcfbf04d65744e2367bb1e7cd780358479f23b1dcf0b0ab6111f48e",
    "E6-384-123": "9d27089cf3145207bb80b9ce8f831a7da29b5fb63d570a762449b4e541dbc887",
    "E6-384-2026": "a6416733e39826b097f7fb82322411f82ce3dd0eeb8955449f695cb3c09e983e",
    "E2-0-42": "c3cb09b3a65e55c6065cd0d9ae669e03d5e92a8c63ee2dd7c2c64a94d7ba760d",
    "E2-0-123": "7f8b7634a3ae0f15fc92da603d00f47e8b33a67045555fd238ae0ca4b3bb5b9e",
    "E2-0-2026": "50757ead4f2b71003b47b9138af817c4e52ad3b649f2419e2a88805863edee6d",
}
TEMPLATE_SHA = "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(x):
    assert isinstance(x, Decimal) and x.is_finite()
    if not x:
        return "0"
    s = format(x, "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def last_boxed(text):
    last = None
    for m in BOX.finditer(text):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += (text[i] == "{") - (text[i] == "}")
            i += 1
        if depth == 0:
            last = text[m.end():i - 1]
    return last


def gold_body(raw):
    body = raw.strip()
    if len(body) >= 2 and body[0] == "$" and body[-1] == "$":
        body = body[1:-1].strip()
    return body


def through_eos(ids, eos):
    for index, token in enumerate(ids):
        if token in eos:
            return ids[:index + 1]
    return ids


def prompt_ids(tokenizer, question):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": PROMPT}, {"role": "user", "content": question}],
        tokenize=True, add_generation_prompt=True,
    )


def generate(net, prompts):
    width = max(map(len, prompts))
    ids = [[PAD] * (width - len(p)) + p for p in prompts]
    masks = [[0] * (width - len(p)) + [1] * len(p) for p in prompts]
    ids = torch.tensor(ids, device=net.device)
    mask = torch.tensor(masks, device=net.device)
    gen = GenerationConfig(
        max_new_tokens=512, do_sample=False, temperature=1.0, top_p=1.0, top_k=50,
        repetition_penalty=1.0, eos_token_id=EOS, pad_token_id=PAD, use_cache=True,
    )
    result = net.generate(input_ids=ids, attention_mask=mask, generation_config=gen)
    return [through_eos(row, EOS) for row in result[:, width:].tolist()]


def score_pair(text, gold):
    raw = extract_answer(text)
    value = None if raw == INVALID_ANS else raw
    end = explicit(text)["value"]
    return {
        "gsm_original": {"value": value, "correct": bool(is_correct(text, {"answer": gold}))},
        "explicit": {"value": end, "correct": bool(end is not None and end == numeric(extract_answer(gold)))},
    }


def score_math(text, boxed):
    body = gold_body(boxed)
    raw = extract_answer(text)
    value = None if raw == INVALID_ANS else raw
    end = explicit(text)["value"]
    gnum = numeric(body)
    if PLAIN.fullmatch(body):
        orig_ok = bool(is_correct(text, {"answer": "#### " + body.replace(",", "")}))
    else:
        orig_ok = False
    return {
        "gsm_original": {"value": value, "correct": orig_ok},
        "explicit": {"value": end, "correct": bool(end is not None and gnum is not None and end == gnum)},
    }, gnum


def math_population(root):
    import pyarrow.parquet as pq
    files = sorted(p for p in root.rglob("test-*.parquet") if p.name.endswith(".parquet"))
    rows = []
    for path in files:
        subject = path.parent.name
        for row in pq.read_table(path, columns=["problem", "level", "solution", "type"]).to_pylist():
            kind = row.get("type") or subject
            ident = hashlib.sha256(f"{kind}\n{row['problem']}\n{row['solution']}".encode()).hexdigest()[:16]
            rows.append({
                "id": ident, "type": kind, "level": row.get("level"),
                "problem": row["problem"], "solution": row["solution"],
            })
    rows.sort(key=lambda r: r["id"])
    if len(rows) != len({r["id"] for r in rows}) or len(rows) != 5000:
        raise SystemExit(f"expected 5000 unique MATH test problems, found {len(rows)} under {root}")
    return rows


def freeze(math_root):
    rows = math_population(math_root)
    joined = "\n".join(r["id"] for r in rows).encode()
    rng = np.random.default_rng(42)
    picked = [int(i) for i in rng.choice(len(rows), size=200, replace=False)]
    chosen = []
    for i in picked:
        row = rows[i]
        boxed = last_boxed(row["solution"])
        if boxed is None:
            raise SystemExit(f"no boxed gold in {row['id']}")
        body = gold_body(boxed)
        chosen.append({
            "id": row["id"], "index": i, "type": row["type"], "level": row["level"],
            "problem": row["problem"], "gold_boxed": body, "gold_numeric": numeric(body),
        })
    lock = {
        "seed": 42,
        "numpy": np.__version__,
        "draw": "numpy.random.default_rng(42).choice(5000, size=200, replace=False)",
        "population_order": "EleutherAI/hendrycks_math test rows, sorted by sha256(type, problem, solution)[:16]",
        "population_sha256": hashlib.sha256(joined).hexdigest(),
        "n_population": 5000,
        "n_numeric_gold": sum(r["gold_numeric"] is not None for r in chosen),
        "items": chosen,
        "written_before_generation": True,
    }
    dest = ROOT / "math_lock.json"
    if dest.exists():
        old = json.loads(dest.read_text())
        if [r["id"] for r in old["items"]] != [r["id"] for r in chosen]:
            raise SystemExit("math_lock.json already exists and does not match this draw")
        print("lock already matches", dest)
        return
    dest.write_text(json.dumps(lock, ensure_ascii=False, indent=2))
    os.fsync(os.open(dest, os.O_RDONLY))
    print(f"froze {dest} numeric_gold={lock['n_numeric_gold']}/200")


def load_tokenizer(path):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if tok.pad_token_id != PAD:
        raise SystemExit(f"pad token {tok.pad_token_id} != {PAD}")
    digest = hashlib.sha256(tok.chat_template.encode()).hexdigest()
    if digest != TEMPLATE_SHA:
        print(f"WARNING chat template sha {digest} != locked {TEMPLATE_SHA}")
    return tok


def load_model(name, device):
    student = ROOT / "models" / "Qwen2.5-0.5B-Instruct"
    teacher = ROOT / "models" / "Qwen2.5-1.5B-Instruct"
    if name == "E1-0-42":
        base, adapter = teacher, None
        weight, expect = teacher / "model.safetensors", TEACHER_SHA
    elif name == "E0-0-42":
        base, adapter = student, None
        weight, expect = student / "model.safetensors", STUDENT_SHA
    elif name in ADAPTER_SHA:
        base, adapter = student, ROOT / "adapters" / name
        weight, expect = adapter / "adapter_model.safetensors", ADAPTER_SHA[name]
    else:
        raise SystemExit(f"unknown instance {name}")
    got = sha256_file(weight)
    if got != expect:
        raise SystemExit(f"{name} weight sha {got} != locked {expect}")
    net = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, trust_remote_code=False,
        torch_dtype=torch.bfloat16, attn_implementation="eager",
    )
    net.requires_grad_(False)
    if adapter:
        net = PeftModel.from_pretrained(net, adapter, is_trainable=False)
    net = net.to(device).eval()
    eos = net.generation_config.eos_token_id
    if eos != EOS and list(eos) != EOS:
        print(f"WARNING model eos {eos} overridden with locked {EOS}")
    return net, got


def load_tasks(names):
    order = json.loads((ROOT / "order.json").read_text())
    svamp = {
        r["ID"]: r for r in json.loads(
            (ROOT / "SVAMP.json").read_text(), parse_float=Decimal, parse_int=Decimal,
        )
    }
    lock = json.loads((ROOT / "math_lock.json").read_text())
    tasks = []
    for name in names:
        if name == "math":
            rows = [{
                "dataset": "MATH", "id": r["id"], "question": r["problem"],
                "gold_boxed": r["gold_boxed"], "answer": None,
            } for r in lock["items"]]
        elif name in ("svamp_seen", "svamp_new"):
            key = "SVAMP_seen" if name == "svamp_seen" else "SVAMP_new"
            rows = []
            for i in order[key]:
                raw = svamp[i]
                rows.append({
                    "dataset": key, "id": i,
                    "question": raw["Body"].strip() + "\n" + raw["Question"].strip(),
                    "gold_boxed": None, "answer": canonical(raw["Answer"]),
                })
        else:
            raise SystemExit(name)
        tasks.append((name, rows))
    return tasks


def done_ids(path):
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text().splitlines():
        if line.strip():
            out.add(json.loads(line)["id"])
    return out


def run_instance(instance, task_name, rows, device, batch):
    dest = ROOT / "out" / f"{task_name}_{instance}.jsonl"
    dest.parent.mkdir(exist_ok=True)
    finished = done_ids(dest)
    todo = [r for r in rows if r["id"] not in finished]
    print(f"{instance} {task_name} remaining {len(todo)}/{len(rows)}", flush=True)
    if not todo:
        return
    net, weight_sha = load_model(instance, device)
    tok = load_tokenizer(ROOT / "models" / ("Qwen2.5-1.5B-Instruct" if instance.startswith("E1") else "Qwen2.5-0.5B-Instruct"))
    gpu = torch.cuda.get_device_name(device)
    with dest.open("a") as f:
        for start in range(0, len(todo), batch):
            chunk = todo[start:start + batch]
            prompts = [prompt_ids(tok, r["question"]) for r in chunk]
            tick = time.time()
            with torch.inference_mode():
                seqs = generate(net, prompts)
            torch.cuda.synchronize()
            for row, seq in zip(chunk, seqs):
                if not seq or len(seq) > 512 or (len(seq) != 512 and seq[-1] not in EOS):
                    raise SystemExit(f"bad generation {instance} {row['id']} n={len(seq)}")
                if set(seq[:-1]).intersection(EOS):
                    raise SystemExit(f"eos inside completion {instance} {row['id']}")
                text = tok.decode(seq, skip_special_tokens=True)
                if row["dataset"] == "MATH":
                    scores, gnum = score_math(text, row["gold_boxed"])
                    answer = row["gold_boxed"]
                else:
                    gnum = numeric(row["answer"])
                    answer = row["answer"]
                    scores = score_pair(text, "#### " + row["answer"])
                f.write(json.dumps({
                    "dataset": row["dataset"], "instance": instance, "id": row["id"],
                    "answer": answer, "gold_numeric": gnum, "text": text, "token_ids": seq,
                    "n_tokens": len(seq), "hit_cap": len(seq) == 512,
                    "finish": "eos" if seq[-1] in EOS else "length", "scores": scores,
                    "weight_sha256": weight_sha, "device": gpu,
                    "transformers": __import__("transformers").__version__,
                    "numpy": np.__version__,
                }, ensure_ascii=False) + "\n")
            f.flush()
            correct = sum(json.loads(line)["scores"]["explicit"]["correct"] for line in dest.read_text().splitlines()[-len(chunk):])
            print(f"{instance} {task_name} {start + len(chunk)}/{len(todo)} {time.time() - tick:.1f}s", flush=True)
    del net
    torch.cuda.empty_cache()


def sanity(device):
    items = json.loads((ROOT / "sanity_gsm8k_e0.json").read_text())
    net, _ = load_model("E0-0-42", device)
    tok = load_tokenizer(ROOT / "models" / "Qwen2.5-0.5B-Instruct")
    prompts = [prompt_ids(tok, r["question"]) for r in items]
    with torch.inference_mode():
        seqs = generate(net, prompts)
    rows = []
    for item, seq in zip(items, seqs):
        text = tok.decode(seq, skip_special_tokens=True)
        rows.append({"id": item["id"], "match": text == item["text"], "n": len(seq), "stored_n": len(tok.encode(item["text"])) if False else None, "text_head": text[:180]})
    n = sum(r["match"] for r in rows)
    (ROOT / "sanity_result.json").write_text(json.dumps({"matches": n, "n": len(rows), "rows": rows}, ensure_ascii=False, indent=2))
    print(f"sanity exact-text matches {n}/{len(rows)}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--math-root", type=Path)
    p.add_argument("--sanity", action="store_true")
    p.add_argument("--gpu", type=int)
    p.add_argument("--instances", default="")
    p.add_argument("--tasks", default="")
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()
    if args.freeze:
        freeze(args.math_root)
        return
    if args.gpu is None:
        p.error("--gpu is required")
    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda", args.gpu)
    if args.sanity:
        sanity(device)
        return
    instances = [x for x in args.instances.split(",") if x]
    tasks = load_tasks([x for x in args.tasks.split(",") if x])
    for name, rows in tasks:
        for instance in instances:
            run_instance(instance, name, rows, device, args.batch)


if __name__ == "__main__":
    main()
