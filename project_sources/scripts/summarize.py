"""Build a new immutable CSV summary from finished and failed run directories."""
import argparse
import csv
import json
import re
from pathlib import Path

from opd.record import ROOT, dump


def records(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def get(path):
    return json.loads(path.read_text())


def steps_for(folder, include_parent=True):
    rows=records(folder/"steps.jsonl")
    if include_parent and (folder/"inputs.json").exists():
        previous=get(folder/"inputs.json").get("resume")
        if previous:
            checkpoint=Path(previous)
            limit=int(checkpoint.name.split("-")[-1])
            rows=[r for r in steps_for(checkpoint.parent) if r["step"]<=limit]+rows
    return rows


def summarize(folder):
    meta=get(folder/"meta.json")
    row=dict(id=folder.name,stage=meta["label"],status=meta["status"],commit=meta["commit"])
    if not (folder/"result.json").exists():
        return row
    result=get(folder/"result.json")
    if "method" not in result:
        return row
    history=steps_for(folder)
    count=sum(x["tokens"] for x in history)
    seconds=sum(x["step_seconds"] for x in history)
    preds=[x for x in records(folder/"predictions.jsonl") if x["role"]==result["method"]]
    chip0_util=[]
    chip0_hbm=[]
    for sample in records(folder/"npu.jsonl"):
        for line in sample["text"].splitlines():
            # Actual board 4 chip 0, physical id 8. Separate the two dies.
            m=re.search(r"\|\s*0\s+8\s*\|[^|]+\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)",line)
            if m:
                chip0_util.append(int(m[1]))
                chip0_hbm.append(int(m[2]))
    row.update(n_train=len(get(folder/"inputs.json")["train"]),steps=result["completed_steps"],
               planned_steps=result["planned_steps"],tokens=count,
               valid_correct=result["validation"]["correct"],valid_n=len(preds),
               valid_accuracy=result["validation"]["accuracy"],
               parsed=sum(x["answer"] is not None for x in preds),
               hit_eval_cap=sum(len(x["token_ids"])==meta["config"]["eval_max"] for x in preds),
               train_tokens_s=count/seconds,train_step_s=seconds,wall_s=result["wall_seconds"],
               allocated_gib=result["peak_allocated_bytes"]/2**30,reserved_gib=result["peak_reserved_bytes"]/2**30,
               chip0_mean_util_pct=sum(chip0_util)/len(chip0_util) if chip0_util else None,
               chip0_peak_hbm_mib=max(chip0_hbm,default=None),samples=len(chip0_util),
               reload_error=result["reload_logit_max_error"],checkpoint=str(folder/result["checkpoint"]))
    for k in ("loss","reverse_kl","entropy"):
        row[k]=sum(s[k]*s["tokens"] for s in history)/count
    row["mean_grad_norm"]=sum(x["grad_norm"] for x in history)/len(history)
    row["rollout_generations"]=sum(x["generated_sequences"] for x in history)+result["offline_generated_sequences"]
    row["rollout_cache_uses"]=sum(x["cached_sequences_used"] for x in history)
    ages=[x["staleness"] for x in history if x["staleness"] is not None]
    row["max_policy_age"]=max(ages,default=None)
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    args=p.parse_args()
    rows=[summarize(f) for f in sorted((ROOT/"runs").iterdir()) if (f/"meta.json").exists()]
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with args.out.open("x") as file:
        writer=csv.DictWriter(file,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(args.out,len(rows))


if __name__=="__main__":
    main()
