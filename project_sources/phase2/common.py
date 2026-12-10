import hashlib
import json
import os
import random
import shlex
import sys
import time
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path

import torch
import torch_npu
import yaml
from dulwich.repo import Repo
from opd.record import ROOT,capture,dump,event,now,sha,software
from opd.experiment import monitor
PH=ROOT/"phase2"
PLAN=yaml.safe_load((PH/"phase2_experiment_plan.yaml").read_text())
ASSETS=ROOT/PLAN["assets"]
CFG=json.loads((ROOT/PLAN["phase1_config"]).read_text())
def read(p):
    return json.loads(p.read_text())
def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x]
def split():
    old=read(ASSETS/"split.json")
    return {"train":old["train_ids"][:1000],"validation":old["validation_ids"]+old["train_ids"][1000:1168],"test":list(range(1319))}
def order(seed):
    ids=split()["train"][:]
    random.Random(seed).shuffle(ids)
    return ids
def revision():
    return Repo(str(PH)).head().decode()
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def successful(stage,method,seed):
    matches=[]
    for p in (PH/"runs").glob("*-"+stage+"-"+method+"-"+str(seed)+"-*"):
        if (p/"meta.json").exists() and read(p/"meta.json")["status"]=="passed":
            matches.append(p)
    if len(matches)>1:
        raise RuntimeError(f"Multiple accepted runs for {stage}/{method}/{seed}")
    return matches[0] if matches else None
def required(stage,method,seed):
    p=successful(stage,method,seed)
    if not p: raise ValueError(f"Missing {stage}/{method}/{seed}")
    return p
@contextmanager
def run_record(stage,method,seed,inputs):
    label=f"{stage}-{method}-{seed}"
    path=PH/"runs"/(time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())+"-"+label+"-"+uuid.uuid4().hex[:8])
    path.mkdir(parents=True)
    inv=read(ASSETS/"assets.json")
    info=dict(id=path.name,stage=stage,method=method,seed=seed,start=now(),status="running",plan=PLAN,base_config=CFG,
              git=revision(),phase1_git=Repo(str(ROOT)).head().decode(),plan_sha=sha(PH/"phase2_experiment_plan.yaml"),
              assets_sha=sha(ASSETS/"assets.json"),model_sha={k:inv[k]["model.safetensors"]["sha256"] for k in ("student","teacher")},
              inputs=inputs,python=sys.version,dependencies=software(),device_map=capture(["npu-smi","info","-m"]),
              driver=Path("/usr/local/Ascend/driver/version.info").read_text(),cann=str(Path("/usr/local/Ascend/cann").resolve()),
              command="bash scripts/run "+shlex.join(sys.orig_argv[2:]),pid=os.getpid())
    dump(path/"meta.json",info)
    print("RUN",path,flush=True)
    start=time.monotonic()
    try:
        with monitor(path):
            yield path
        info["status"]="passed"
    except BaseException:
        info.update(status="failed",error=traceback.format_exc())
        raise
    finally:
        info.update(end=now(),elapsed=time.monotonic()-start)
        dump(path/"meta.json",info)
@contextmanager
def stage(log,name,step):
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    initial=torch.npu.memory_allocated()
    start=time.perf_counter()
    yield
    torch.npu.synchronize()
    event(log/"timing.jsonl",dict(stage=name,step=step,seconds=time.perf_counter()-start,
          base_allocated=initial,peak_allocated=torch.npu.max_memory_allocated(),peak_reserved=torch.npu.max_memory_reserved()))
def check_assets():
    # The first run records its plan in meta.json before model loading. Recheck
    # those original receipts on re-entry so a new config cannot reuse old runs.
    expected=sha(PH/"phase2_experiment_plan.yaml")
    current_assets=sha(ASSETS/"assets.json")
    for path in (PH/"runs").glob("*/meta.json"):
        previous=read(path)
        if previous["plan_sha"]!=expected or previous["assets_sha"]!=current_assets or previous["base_config"]!=CFG:
            raise RuntimeError(f"Protocol mismatch with {path.parent.name}; start a separate model-pair protocol")
    for k,values in read(ASSETS/"assets.json").items():
        for rel,x in values.items():
            p=Path(CFG[k])/rel
            if (p.stat().st_size,p.stat().st_mtime_ns)!=(x["bytes"],x["mtime_ns"]):
                raise RuntimeError(f"Input drift {p}")
