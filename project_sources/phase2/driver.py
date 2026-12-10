"""Run one logical device sequentially; re-entry reuses completed, audited jobs."""
import argparse
import csv
import fcntl
import json
import math
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

from opd.data import read_split
from opd.record import ROOT,dump,now,sha
from phase2.common import PH,PLAN,CFG,ASSETS,required,successful,read,lines,order,split,digest

TRAIN=["E2","E3","E6","E4","E5"]
SEEDS=PLAN["seeds"]
def allmeta():
    return [read(p) for p in (PH/"runs").glob("*/meta.json")]
def consumed():
    return sum(m.get("elapsed",0) for m in allmeta())/3600
def check_output(path):
    m=read(path/"meta.json")
    result=read(path/"result.json")
    assert m["status"]=="passed"
    preds=lines(path/"predictions.jsonl")
    assert [p["row"] for p in preds]==m["inputs"]["evaluate"] and len({p["row"] for p in preds})==len(preds)
    metric=result.get("evaluation",result.get("validation"))
    assert metric["correct"]==sum(r["correct"] for r in preds) and metric["n"]==len(preds)
    if m["stage"] in {"train","pilot"}:
        steps=lines(path/"steps.jsonl")
        assert [i for step in steps for i in step["rows"]]==m["inputs"]["train"]
        assert len(steps)==len(m["inputs"]["train"])//8 and result["reload_delta"]==0
        assert all(math.isfinite(s["loss"]) and math.isfinite(s["grad_norm"]) and s["grad_norm"]>0 for s in steps)
        assert sum(s["tokens"] for s in steps)==result["train_tokens"] and (path/result["checkpoint"]/"training.pt").stat().st_size>0
        if m["method"]=="E4":
            src=ROOT/"runs"/result["source_id"] if m["stage"]=="pilot" else required("train","E3",m["seed"])
            assert sha(src/"contexts.jsonl")==result["trajectory_hash"]
        if m["method"]=="E6":
            rows=lines(path/"contexts.jsonl")
            assert all(r["version"]==j and r["step"]==j+1 for j,r in enumerate(rows))
        if m["method"]=="E5":
            online=required("train","E6",m["seed"])
            assert lines(path/"contexts.jsonl")[0]["tokens"]==lines(online/"contexts.jsonl")[0]["tokens"]
    else:
        assert len(preds)==(1319 if m["stage"]=="test" else 200)


def launch(stage,method,seed):
    done=successful(stage,method,seed)
    if done:
        check_output(done)
        return done
    if consumed()>=PLAN["budgets"]["stage_npu_hours"]:
        raise TimeoutError("Stage NPU-hour cap reached")
    if shutil.disk_usage(PH).free/2**30<PLAN["budgets"]["minimum_free_gib"]:
        raise OSError("Insufficient free disk")
    log=PH/"logs"/f"{stage}-{method}-{seed}-{uuid.uuid4().hex[:8]}.log"
    cmd=["bash","scripts/run","-m","phase2.engine",stage,method,str(seed)]
    print(now(),"START",stage,method,seed,log.name,flush=True)
    remaining=(PLAN["budgets"]["stage_npu_hours"]-consumed())*3600
    try:
        with log.open("x") as stream:
            subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=min(PLAN["budgets"]["per_job_wall_seconds"],remaining))
    except BaseException as e:
        for p in (PH/"runs").glob(f"*-{stage}-{method}-{seed}-*/meta.json"):
            m=read(p)
            if m["status"]=="running":
                from datetime import datetime,timezone
                m.update(status="failed",end=now(),elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(m["start"])).total_seconds(),error=str(e))
                dump(p,m)
        raise
    value=required(stage,method,seed)
    check_output(value)
    text=log.read_text().lower()
    if any(x in text for x in ("fall back to cpu","falling back to cpu","fallback to cpu","not currently supported on the npu backend")):
        raise RuntimeError(f"Detected fallback: {log}")
    print(now(),"PASS",value.name,"hours",round(consumed(),4),flush=True)
    return value


def lock_test(roster):
    target=PH/"locks/test.json"
    keys={}
    ids={}
    for method,seed in roster:
        m=required("baseline" if method in ["E0","E1"] else "train",method,seed)
        ids[f"{method}-{seed}"]=m.name
        if method in ["E0","E1"]:
            keys[f"{method}-{seed}"]=read(ASSETS/"assets.json")["teacher" if method=="E1" else "student"]["model.safetensors"]["sha256"]
        else:
            keys[f"{method}-{seed}"]=read(m/"result.json")["adapter_sha"]
    value=dict(protocol=sha(PH/"phase2_experiment_plan.yaml"),checkpoints=keys,runs=ids,test_ids=split()["test"],selection="last",order=roster)
    if target.exists():
        old=read(target)
        assert old["checkpoints"]==keys and old["protocol"]==value["protocol"]
    else:
        dump(target,dict(locked_at=now(),**value))
    # Identity-only leakage audit. No test inference or score is consulted here.
    normalize=lambda q:" ".join(q.lower().split())
    rows=read_split(CFG["dataset"],"train")
    tests=read_split(CFG["dataset"],"test")
    tr={normalize(rows[i]["question"]) for i in split()["train"]}
    va={normalize(rows[i]["question"]) for i in split()["validation"]}
    overlaps=[i for i,r in enumerate(tests) if normalize(r["question"]) in tr|va]
    dump(PH/"locks/leakage.json",dict(train_validation=len(tr&va),official_overlap_ids=overlaps,test_size=len(tests)))
    if overlaps or tr&va or len(tests)!=1319: raise ValueError("Split integrity gate failed")


def main():
    p=argparse.ArgumentParser();p.add_argument("--initial-in-progress",action="store_true")
    args=p.parse_args()
    lock=(PH/"locks/controller.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.initial_in_progress:
        for _ in range(900):
            if successful("baseline","E1",42): break
            if any(m["status"]=="failed" for m in allmeta()): raise RuntimeError("Initial task failed")
            time.sleep(2)
        else: raise TimeoutError("Initial jobs incomplete")
    launch("pilot","E4",43127)
    e0=launch("baseline","E0",42);e1=launch("baseline","E1",42)
    b0,b1=[read(p/"result.json")["evaluation"] for p in (e0,e1)]
    if b1["correct"]<=b0["correct"] or b1["parsed"]==0:
        raise RuntimeError("Validation teacher capability gate failed; evaluate another model pair")
    roster=[("E0",42),("E1",42)]
    for seed in SEEDS:
        for method in TRAIN:
            launch("train",method,seed)
            roster.append((method,seed))
        if seed==42:
            # Empirical reservation for remaining seeds and all tests on this die.
            validation=max(read(p/"result.json")["evaluation"]["seconds"] for p in (e0,e1))
            train_cost=sum(read(required("train",m,42)/"meta.json")["elapsed"] for m in TRAIN)
            projected=consumed()+(2*train_cost+17*validation*math.ceil(1319/PLAN["eval_batch"])/math.ceil(200/PLAN["eval_batch"]))/3600
            dump(PH/"locks/budget-42.json",dict(used=consumed(),projected_hours=projected,limit=PLAN["budgets"]["stage_npu_hours"]))
            if projected>PLAN["budgets"]["stage_npu_hours"]:
                raise RuntimeError("Projected full roster exceeds budget; prioritize core repeats before testing")
    lock_test(roster)
    for method,seed in roster:
        launch("test",method,seed)
    print(now(),"ALL FORMAL JOBS AUDITED",flush=True)

if __name__=="__main__":
    main()
