import json
import random
import re
from decimal import Decimal
from pathlib import Path

import pyarrow as pa


def read_split(root, split):
    folder = Path(root) / split
    state = json.loads((folder / "state.json").read_text())
    rows = []
    for entry in state["_data_files"]:
        with pa.memory_map(str(folder / entry["filename"]), "r") as mmap:
            rows.extend(pa.ipc.open_stream(mmap).read_all().to_pylist())
    return rows


def split_ids(count, seed):
    indices = list(range(count))
    random.Random(seed).shuffle(indices)
    return {"validation": indices[:32], "train": indices[32:]}


def prompt_ids(tokenizer, instruction, question):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": instruction}, {"role": "user", "content": question}],
        tokenize=True, add_generation_prompt=True,
    )


def gold_ids(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]


def answer(text):
    # Strict final non-empty line. Reject trailing commentary and malformed commas.
    lines = text.strip().splitlines()
    if not lines:
        return None
    match = re.fullmatch(r"\s*####\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*", lines[-1])
    if not match:
        return None
    return str(Decimal(match.group(1).replace(",", "")).normalize())


def through_eos(ids, eos):
    for index, token in enumerate(ids):
        if token in eos:
            return ids[:index + 1]
    return ids
