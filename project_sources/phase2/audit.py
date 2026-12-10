"""Cross-check final predictions, checkpoint locks, device telemetry and input contents."""
import re
from collections import Counter
from pathlib import Path
from opd.data import answer,read_split
from opd.model import tokenizer
from opd.record import dump,sha
from phase2.common import PH,PLAN,CFG,ASSETS,read,lines,order,split,required


def verify():
    lock=read(PH/"locks/test.json")
    assert lock["protocol"]==sha(PH/"phase2_experiment_plan.yaml")
    data={s:read_split(CFG["dataset"],s) for s in ("train","test")}
    tok=tokenizer(CFG["student"])
    counts=Counter()
    device_stats={}
    for key,weight_sha in lock["checkpoints"].items():
        method,s=key.split("-");seed=int(s)
        parent=required("baseline" if method in ("E0","E1") else "train",method,seed)
        test=required("test",method,seed)
        assert read(test/"meta.json")["inputs"]["parent"]==(parent.name if method not in ("E0","E1") else None)
        if method not in ("E0","E1"):
            r=read(parent/"result.json");ck=parent/r["checkpoint"]
            assert weight_sha==sha(ck/"adapter_model.safetensors") and (ck/"training.pt").stat().st_size>0 and r["reload_delta"]==0
            steps=lines(parent/"steps.jsonl")
            assert [i for x in steps for i in x["rows"]]==order(seed) and [x["step"] for x in steps]==list(range(1,126))
            counts["final_adapters"]+=1
        for p,name in [(test,"test"),(parent,"validation")]:
            rows=lines(p/"predictions.jsonl");source=data["test" if name=="test" else "train"]
            assert [x["row"] for x in rows]==split()[name]
            for i in range(0,len(rows),96):
                group=rows[i:i+96]
                decoded=tok.batch_decode([x["token_ids"] for x in group],skip_special_tokens=True)
                for text,x in zip(decoded,group,strict=True):
                    gold=answer(source[x["row"]]["answer"]);got=answer(text)
                    assert x["raw"]==text and x["answer"]==got and x["gold"]==gold and gold is not None
                    assert x["correct"]==(got==gold) and x["question"]==source[x["row"]]["question"]
                    assert x["length"]==len(x["token_ids"])<=512
            counts[name+"_scored_rows"]+=len(rows)
            meta=read(p/"meta.json")
            assert meta["plan_sha"]==lock["protocol"] and meta["base_config"]==CFG
            mapping=next(v.split() for v in meta["device_map"]["text"].splitlines()
                         if len(v.split())==5 and v.split()[2]==str(PLAN["device"]))
            board,local_chip=mapping[:2]
            process_pattern=re.compile(r"\|\s*"+re.escape(board)+r"\s+(\d+)\s*\|\s*(\d+)\s*\|")
            own=set();others=set()
            for sample in lines(p/"npu.jsonl"):
                for chip,pid in process_pattern.findall(sample["text"]):
                    if int(pid)==meta["pid"]:own.add(int(chip))
                    elif chip==local_chip:others.add(int(pid))
            assert not own.difference({int(local_chip)})
            device_stats[p.name]=dict(visible_own_chips=sorted(own),other_pids_sampled_on_chip0=sorted(others))
    inv=read(ASSETS/"assets.json")
    for role,entries in inv.items():
        for rel,x in entries.items():
            f=Path(CFG[role])/rel
            assert sha(f)==x["sha256"] and f.stat().st_mtime_ns==x["mtime_ns"]
            counts["pinned_shared_files"]+=1
    assert counts["test_scored_rows"]==17*1319 and counts["validation_scored_rows"]==17*200
    dump(PH/"products/final_audit.json",dict(counts=dict(counts),device_samples=device_stats,
         metadata_no_observed_own_process=sum(not v["visible_own_chips"] for v in device_stats.values()),
         other_process_jobs=sum(bool(v["other_pids_sampled_on_chip0"]) for v in device_stats.values()),test_lock_sha=sha(PH/"locks/test.json")))
