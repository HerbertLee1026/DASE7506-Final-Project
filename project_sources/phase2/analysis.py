"""Derive tables, paired test-item error records and conclusions from immutable run artifacts."""
import argparse
import csv
import json
import math
import re
import statistics as st
import sys
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
from opd.record import ROOT,now
from phase2.common import PH,PLAN,read,lines,successful,required
NAMES={"E0":"Student","E1":"Teacher","E2":"SFT","E3":"Sequence KD","E4":"Offline Logit KD","E5":"Frozen Student KD","E6":"OPD"}


def table(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=keys);w.writeheader();w.writerows(rows)


@lru_cache(maxsize=1)
def controller_hours():
    values={}
    for p in sorted((PH/"logs").glob("controller-*.log")):
        start=None
        for line in p.read_text().splitlines():
            parts=line.split()
            if len(parts)<3 or parts[1] not in {"START","PASS"}:
                continue
            timestamp=datetime.fromisoformat(parts[0])
            if parts[1]=="START":
                start=timestamp
            elif start:
                values[parts[2]]=(timestamp-start).total_seconds()/3600
                start=None
    return values


def catalog():
    ret=[]
    for directory,phase in [(ROOT/"runs",1),(PH/"runs",2)]:
        for p in sorted(directory.glob("*/meta.json")):
            m=read(p)
            row=dict(phase=phase,id=p.parent.name,status=m["status"],stage=m.get("stage",m.get("label")),method=m.get("method",m.get("config",{}).get("method")),
                     seed=m.get("seed",m.get("config",{}).get("seed")),start=m["start"],end=m.get("end"),hours=m.get("elapsed",0)/3600 if phase==2 else None,
                     git=m.get("git",m.get("commit")),command=m.get("command"),path=str(p.parent.relative_to(ROOT)),error=m.get("error",m.get("traceback")))
            if (p.parent/"result.json").exists():
                r=read(p.parent/"result.json");v=r.get("validation",r.get("evaluation",{}))
                row.update(correct=v.get("correct"),questions=v.get("n",v.get("total")),extracted=v.get("parsed"),
                           tokens=r.get("train_tokens",r.get("training_tokens")),updates=r.get("steps",r.get("completed_steps")),checkpoint=r.get("checkpoint"))
            row["controller_start_to_verified_h"]=controller_hours().get(p.parent.name)
            ret.append(row)
    for meth in NAMES:
        for seed in [42] if meth in ("E0","E1") else PLAN["seeds"]:
            for stage in ["baseline" if meth in ("E0","E1") else "train","test"]:
                if not any(r["phase"]==2 and r["stage"]==stage and r["method"]==meth and r["seed"]==seed for r in ret):
                    ret.append(dict(phase=2,stage=stage,method=meth,seed=seed,status="not_run"))
    return ret


def pilot_controls():
    sources={"E0":("sft","student"),"E1":("sft","teacher"),"E2":("sft","sft"),"E3":("sequence","sequence"),
             "E5":("frozen","frozen"),"E6":("opd","opd")}
    items=[]
    for method in NAMES:
        if method=="E4":
            path=required("pilot","E4",43127)
            pp=lines(path/"predictions.jsonl")
            source="Phase 2 minimal supplement"
        else:
            tag,role=sources[method]
            path=next((ROOT/"runs").glob("*-"+tag+"-pilot-*"))
            pp=[v for v in lines(path/"predictions.jsonl") if v["role"]==role]
            source="Phase 1 reused"
        assert len(pp)==32
        items.append(dict(method=method,seed=43127,source=source,source_run=path.name,validation_n=len(pp),
                          correct=sum(x["correct"] for x in pp),parsed=sum(x["answer"] is not None for x in pp),
                          cap=192,train_examples=0 if method in ("E0","E1") else 200,
                          updates=0 if method in ("E0","E1") else 25))
    return items


def timing():
    out=[]
    for path in sorted((PH/"runs").glob("*/timing.jsonl")):
        m=read(path.parent/"meta.json");data=lines(path);total=sum(r["seconds"] for r in data)
        sets=defaultdict(list)
        for r in data:
            sets[r["stage"],"all"].append(r)
            if r["stage"]=="evaluation":
                period="first" if r["step"]==0 else "later"
            else:
                period="setup" if r["step"]==0 else "first" if r["step"]==1 else "later"
            sets[r["stage"],period].append(r)
        for (name,period),sample in sets.items():
            secs=[r["seconds"] for r in sample]
            out.append(dict(run=m["id"],method=m["method"],seed=m["seed"],kind=m["stage"],stage=name,period=period,n=len(secs),
                      seconds=sum(secs),mean_s=st.mean(secs),p95_s=np.percentile(secs,95),percent_of_instrumented_job=100*sum(secs)/total,
                      peak_allocated_gib=max(r["peak_allocated"] for r in sample)/2**30,
                      peak_reserved_gib=max(r["peak_reserved"] for r in sample)/2**30,
                      largest_increment_gib=max(r["peak_allocated"]-r["base_allocated"] for r in sample)/2**30))
    return out


def pred(path):
    return lines(path/"predictions.jsonl")


def hardware_samples(path):
    mapping=read(path/"meta.json")["device_map"]["text"].splitlines()
    chip=next(r.split() for r in mapping if len(r.split())==5 and r.split()[2]=="0")
    pattern=re.compile(r"\|\s*"+chip[1]+r"\s+"+chip[3]+r"\s*\|[^|]+\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*\d+")
    values=[m.groups() for sample in lines(path/"npu.jsonl") for m in pattern.finditer(sample["text"])]
    return (st.mean(int(v[0]) for v in values),max(int(v[1]) for v in values)) if values else (None,None)


def metrics(split_name,method,seed):
    label="baseline" if method in ("E0","E1") else "train"
    model=successful(label,method,seed)
    job=successful("test",method,seed) if split_name=="test" else model
    if not model or not job: return None
    data=pred(job);r=read(model/"result.json");n=len(data)
    if not n:return None
    acc=100*sum(x["correct"] for x in data)/n
    eval_batch=read(job/"meta.json")["inputs"]["eval_batch"]
    slots=sum(len(g)*max(q["length"] for q in g) for g in
              (data[i:i+eval_batch] for i in range(0,n,eval_batch)))
    standalone=r.get("standalone_train_s",0)/3600
    steps=lines(model/"steps.jsonl") if (model/"steps.jsonl").exists() else []
    tokens=r.get("train_tokens",0)
    e0=successful("test" if split_name=="test" else "baseline","E0",42)
    e1=successful("test" if split_name=="test" else "baseline","E1",42)
    getacc=lambda p:100*sum(x["correct"] for x in pred(p))/len(pred(p))
    a0=getacc(e0) if e0 else None;a1=getacc(e1) if e1 else None
    gain=acc-a0 if a0 is not None else None
    h=read(model/"meta.json")["elapsed"]/3600
    util,hbm=hardware_samples(model)
    test_h=read(job/"meta.json")["elapsed"]/3600 if split_name=="test" else 0
    return dict(row_type="seed",split=split_name,method=method,name=NAMES[method],seed=seed,n_seeds=1,n_items=n,correct=sum(q["correct"] for q in data),
            accuracy_pct=acc,gain_pp=gain,gap_recovery_pct=100*gain/(a1-a0) if a0 is not None and a1 is not None and a1>a0 else None,
            extraction_pct=100*sum(q["answer"] is not None for q in data)/n,mean_generated=st.mean(q["length"] for q in data),
            hit_cap_pct=100*sum(q["hit_cap"] for q in data)/n,decode_slot_fill_pct=100*sum(q["length"] for q in data)/slots,
            train_tokens=tokens,rollout_tokens=r.get("rollout_tokens",0),
            physical_train_h=r.get("physical_train_s",0)/3600,shared_teacher_generation_h=r.get("shared_generation_s",0)/3600,
            standalone_train_h=standalone,validation_job_h=h,test_job_h=test_h,total_physical_npu_h=h+test_h,
            train_peak_gib=r.get("peak_train_b",0)/2**30 if steps else None,
            train_tokens_per_s=tokens/(3600*standalone) if standalone else None,gain_pp_per_train_h=gain/standalone if gain is not None and standalone else None,
            mean_train_loss=sum(s["tokens"]*s["loss"] for s in steps)/tokens if steps else None,
            mean_train_kl=sum(s["tokens"]*s["kl"] for s in steps)/tokens if steps and steps[0]["kl"] is not None else None,
            padding_pct=100*(1-sum(s["allocated_tokens"] for s in steps)/sum(s["padded_slots"] for s in steps)) if steps else None,
            controller_model_job_h=controller_hours().get(model.name),controller_test_job_h=controller_hours().get(job.name) if split_name=="test" else None,
            mean_sampled_model_job_aicore_pct=util,max_sampled_model_job_hbm_mib=hbm,model_run=model.name,evaluation_run=job.name)


def aggregate(rows):
    out=[]
    for split_name in ("validation","test"):
        for method in NAMES:
            group=[r for r in rows if r["split"]==split_name and r["method"]==method]
            if not group:continue
            r=dict(row_type="mean",split=split_name,method=method,name=NAMES[method],n_seeds=len(group),n_items=group[0]["n_items"])
            for key in ["accuracy_pct","gain_pp","gap_recovery_pct","extraction_pct","mean_generated","hit_cap_pct","train_tokens","rollout_tokens","standalone_train_h",
                        "physical_train_h","total_physical_npu_h","train_peak_gib","gain_pp_per_train_h","train_tokens_per_s","padding_pct","decode_slot_fill_pct","mean_train_loss","mean_train_kl"]:
                values=[s[key] for s in group if s[key] is not None]
                if values:
                    r[key]=st.mean(values)
                    r[key+"_sd"]=st.stdev(values) if len(values)>1 else None
            out.append(r)
    return out


def errors(out,rows):
    baseline=successful("test","E0",42);teacher=successful("test","E1",42)
    if not baseline or not teacher:return []
    s0=pred(baseline);t0=pred(teacher);paired=[]
    with (out/"error_analysis.jsonl").open("w") as file:
        for r in rows:
            if r["split"]!="test":continue
            data=pred(PH/"runs"/r["evaluation_run"])
            for q,b,t in zip(data,s0,t0,strict=True):
                assert q["row"]==b["row"]==t["row"] and q["gold"]==b["gold"]==t["gold"]
                category="correct" if q["correct"] else ("no_parse_at_cap" if q["hit_cap"] else "no_parse_before_cap") if q["answer"] is None else "parsed_wrong"
                change="gain" if q["correct"] and not b["correct"] else "loss" if b["correct"] and not q["correct"] else "same"
                obj=dict(method=r["method"],seed=r["seed"],row=q["row"],category=category,classification="automatic",change_vs_E0=change,
                         gold=q["gold"],extracted=q["answer"],teacher_correct=t["correct"],length=q["length"],correct=q["correct"],source=r["evaluation_run"],
                         question=q["question"],output_suffix=q["raw"][-220:])
                file.write(json.dumps(obj,ensure_ascii=False)+"\n")
        for seed in PLAN["seeds"]:
            paths=[successful("test",m,seed) for m in ("E4","E5","E6")]
            if not all(paths):continue
            arrays=[np.array([q["correct"] for q in pred(p)],dtype=float) for p in paths]
            for idx,method in enumerate(["E4","E5"]):
                delta=arrays[2]-arrays[idx]
                rng=np.random.default_rng(43127);dist=np.array([delta[rng.integers(len(delta),size=len(delta))].mean()*100 for _ in range(2000)])
                paired.append(dict(seed=seed,comparison="E6-"+method,difference_pp=100*delta.mean(),
                    wins=int((delta>0).sum()),losses=int((delta<0).sum()),item_bootstrap95_low=np.percentile(dist,2.5),
                    item_bootstrap95_high=np.percentile(dist,97.5)))
    return paired


def rollout_audit(rows):
    from opd.data import answer
    from opd.model import tokenizer
    from phase2.common import CFG
    tok=tokenizer(CFG["student"])
    out=[]
    by_hash={}
    for row in rows:
        if row["split"]!="validation" or row["method"] not in ("E3","E4","E5","E6"):
            continue
        path=PH/"runs"/row["model_run"]
        result=read(path/"result.json")
        if row["method"]=="E4":
            path=PH/"runs"/result["source_id"]
        key=result["trajectory_hash"]
        if key not in by_hash:
            ids=[s for batch in lines(path/"contexts.jsonl") for s in batch["tokens"]]
            texts=tok.batch_decode(ids,skip_special_tokens=True)
            by_hash[key]=dict(n=len(ids),parsed=sum(answer(t) is not None for t in texts),hit_cap=sum(len(s)==96 for s in ids),
                              eos=sum(s[-1] in (151645,151643) for s in ids),mean_length=st.mean(len(s) for s in ids))
        out.append(dict(method=row["method"],seed=row["seed"],source=path.name,context_sha=key,**by_hash[key]))
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument("--partial",action="store_true");a=p.parse_args()
    out=PH/"products"/"progress" if a.partial else PH
    out.mkdir(exist_ok=True,parents=True)
    allrows=catalog();t=timing();data=[]
    for split_name in ("validation","test"):
        for method in NAMES:
            for seed in [42] if method in ("E0","E1") else PLAN["seeds"]:
                row=metrics(split_name,method,seed)
                if row:data.append(row)
    if not a.partial and len(data)!=34: raise RuntimeError("Final report requires 34 measured evaluations")
    agg=aggregate(data)
    table(out/"all_experiments.csv",allrows)
    table(out/"stage_timing_summary.csv",t)
    table(out/"method_comparison.csv",data+agg)
    table((out if a.partial else PH/"products")/"pilot_comparison.csv",pilot_controls())
    if not a.partial:
        from phase2.audit import verify
        verify()
        pairs=errors(out,data);table(out/"products"/"paired_bootstrap.csv",pairs)
        table(out/"products"/"rollout_summary.csv",rollout_audit(data))
        from phase2.figures import render
        from phase2.report import write
        render(data,agg,t);write(data,agg,t,pairs,allrows)

if __name__=="__main__":
    main()
