import argparse
import json
import math
import os
import random
import threading
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
import torch_npu
from peft import get_peft_model_state_dict, set_peft_model_state_dict

from .data import answer, gold_ids, prompt_ids, read_split
from .loss import aligned, objective, pack
from .model import generate, model, tokenizer
from .record import ROOT, capture, dump, event, now, record, sha


METHODS = ("sft","sequence","logit","frozen","opd")


def sync():
    torch.npu.synchronize()


@contextmanager
def timer(times, name):
    sync()
    start=time.perf_counter()
    try:
        yield
    finally:
        sync()
        times[name]=times.get(name,0.) + time.perf_counter()-start


@contextmanager
def monitor(folder):
    stop=threading.Event()
    def sample():
        while not stop.is_set():
            result=capture(["npu-smi","info"])
            event(folder/"npu.jsonl",dict(time=now(),**result))
            stop.wait(4)
    thread=threading.Thread(target=sample,daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def passed(path, label):
    meta=json.loads((path/"meta.json").read_text())
    if meta["status"]!="passed" or meta["label"]!=label:
        raise ValueError(f"Missing passed gate {label} in {path}")
    return meta


def check_assets(path,c):
    meta=passed(path,"assets")
    for key, records in json.loads((path/"assets.json").read_text()).items():
        if meta["config"][key]!=c[key] or meta["config"]["seed"]!=c["seed"]:
            raise ValueError("Asset path or split seed changed; validate again")
        for name, entry in records.items():
            p=Path(c[key])/name
            if (p.stat().st_size,p.stat().st_mtime_ns)!=(entry["bytes"],entry["mtime_ns"]):
                raise ValueError(f"Asset changed: {p}; rehash before training")


def evaluation(net,tok,rows,idx,c,folder,step,role):
    correct=0
    batch=c[c["scale"]]["batch"]
    for start in range(0,len(idx),batch):
        group=idx[start:start+batch]
        prompts=[prompt_ids(tok,c["prompt"],rows[i]["question"]) for i in group]
        out=generate(net,prompts,tok.pad_token_id,net.generation_config.eos_token_id,c["eval_max"],False)
        for i,ids in zip(group,out):
            raw=tok.decode(ids,skip_special_tokens=True)
            extracted,expected=answer(raw),answer(rows[i]["answer"])
            ok=extracted is not None and extracted==expected
            correct+=ok
            event(folder/"predictions.jsonl",dict(row=i,role=role,step=step,question=rows[i]["question"],
                  raw=raw,token_ids=ids,answer=extracted,gold=expected,correct=ok))
    return {"correct":correct,"total":len(idx),"accuracy":correct/len(idx)}


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.npu.manual_seed(seed)


def trainable(net):
    params=[p for n,p in net.named_parameters() if p.requires_grad]
    assert params and all("lora_" in n for n,p in net.named_parameters() if p.requires_grad)
    return params


def checkpoint(folder,step,net,opt,state):
    tmp=folder/f".checkpoint-{step}.tmp"
    tmp.mkdir()
    net.save_pretrained(tmp,save_embedding_layers=False)
    torch.save(dict(optimizer=opt.state_dict(),rng=torch.get_rng_state(),npu_rng=torch.npu.get_rng_state(),
                    python_rng=random.getstate(),**state,step=step),tmp/"training.pt")
    path=folder/f"checkpoint-{step}"
    tmp.rename(path)
    return path


def restore(path,net,opt):
    from safetensors.torch import load_file
    values=load_file(str(path/"adapter_model.safetensors"))
    set_peft_model_state_dict(net,values)
    loaded=get_peft_model_state_dict(net)
    assert loaded.keys()==values.keys() and all(torch.equal(loaded[k].cpu(),v) for k,v in values.items())
    # Only open project-generated, trusted optimizer checkpoints.
    state=torch.load(path/"training.pt",map_location="cpu",weights_only=False)
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    torch.npu.set_rng_state(state["npu_rng"])
    random.setstate(state["python_rng"])
    return state


def setup_cache(method,folder,train_idx,batch,rows,prompts,tok,student,teacher,c,device,times):
    cache={}
    if method not in {"sequence","logit","frozen"}:
        return cache
    for start in range(0,len(train_idx),batch):
        group=train_idx[start:start+batch]
        ps=[prompts[i] for i in group]
        with torch.no_grad(),timer(times,"offline_preparation"):
            if method=="logit":
                rs=[gold_ids(tok,rows[i]["answer"]) for i in group]
                ids,attn,valid=pack(ps,rs,tok.pad_token_id,device)
                target=aligned(teacher(ids,attention_mask=attn,use_cache=False).logits,valid)
                path=folder/f"targets-{start}.pt"
                torch.save(target.cpu(),path)
                cache[start]=dict(tokens=rs,targets=str(path),version=None)
            else:
                policy=teacher if method=="sequence" else student
                rs=generate(policy,ps,tok.pad_token_id,policy.generation_config.eos_token_id,c["rollout_max"],True)
                cache[start]=dict(tokens=rs,version="teacher" if method=="sequence" else 0)
            event(folder/"contexts.jsonl",dict(start=start,rows=group,source=method,**cache[start]))
    return cache


def run_training(folder,c,asset_dir,resume,limit,profile):
    method,scale=c["method"],c["scale"]
    if c["precision"]!="bfloat16" or c["temperature"]!=1 or c["token_selection"]!="all_completion_through_first_eos":
        raise ValueError("Unsupported Phase 1 precision, temperature or token selection")
    interval=c["rollout_refresh_interval"]
    if interval<1 or (method!="opd" and interval!=1):
        raise ValueError("Refresh interval must be positive and applies to OPD")
    if method=="opd" and c["loss_type"] not in ("reverse_kl","forward_kl"):
        raise ValueError("Unsupported distillation loss")
    check_assets(asset_dir,c)
    device=torch.device("npu",c["device"])
    torch.npu.set_device(device)
    seed_all(c["seed"])
    torch.npu.reset_peak_memory_stats()
    start_time=time.perf_counter()
    times={}
    rows=read_split(c["dataset"],"train")
    spec=c[scale]
    split=json.loads((asset_dir/"split.json").read_text())
    train_idx=split["train_ids"][:spec["size"]]
    val_idx=split["validation_ids"][:spec["validation"]]
    if not (0<len(train_idx)==spec["size"] and 0<len(val_idx)==spec["validation"] and spec["batch"]>0):
        raise ValueError("Invalid sample counts")
    dump(folder/"inputs.json",dict(assets=asset_dir.name,manifest_sha256=sha(asset_dir/"assets.json"),
         source_split_sha256=sha(asset_dir/"split.json"),train=train_idx,validation=val_idx,resume=str(resume) if resume else None))
    with timer(times,"load"):
        tok=tokenizer(c["student"])
        student=model(c["student"],device,c,lora=True)
        teacher=model(c["teacher"],device,c)
        params=trainable(student)
        assert all(not p.requires_grad for p in teacher.parameters())
        optim=torch.optim.AdamW(params,lr=c["lr"],betas=tuple(c["betas"]),eps=c["eps"],weight_decay=c["weight_decay"],foreach=False)
    prompts={i:prompt_ids(tok,c["prompt"],rows[i]["question"]) for i in train_idx}
    batch=spec["batch"]
    steps=math.ceil(len(train_idx)/batch)*interval
    train_end=steps if limit is None else min(limit,steps)
    if resume:
        source=json.loads((resume.parent/"meta.json").read_text())
        source_inputs=json.loads((resume.parent/"inputs.json").read_text())
        if source["config"]!=c or source_inputs["manifest_sha256"]!=sha(asset_dir/"assets.json"):
            raise ValueError("Resume config or input mismatch")
        state=restore(resume,student,optim)
        step,cache,current,total=state["step"],state["cache"],state["current"],state["tokens"]
        if step>=train_end:
            raise ValueError("Resume endpoint must exceed checkpoint step")
    else:
        cache=setup_cache(method,folder,train_idx,batch,rows,prompts,tok,student,teacher,c,device,times)
        step,current,total=0,None,0
    initial_step=step
    start_tokens=total
    if step==0 and method=="sft":
        with timer(times,"base_evaluation"):
            dump(folder/"base-evaluation.json",{role:evaluation(net,tok,rows,val_idx,c,folder,0,role)
                 for role,net in [("student",student),("teacher",teacher)]})
    initial=[p.detach().clone() for p in params]
    while step<train_end:
        start=(step//interval)*batch
        group=train_idx[start:start+batch]
        ps=[prompts[i] for i in group]
        timing={}
        tick=time.perf_counter()
        version=None
        generations=0
        reuse=0
        if method=="opd":
            with timer(timing,"rollout"):
                if step%interval==0:
                    rs=generate(student,ps,tok.pad_token_id,student.generation_config.eos_token_id,c["rollout_max"],True)
                    current=dict(tokens=rs,version=step)
                    generations=len(rs)
                else:
                    reuse=len(group)
                rs,version=current["tokens"],current["version"]
        elif method=="sft":
            rs=[gold_ids(tok,rows[i]["answer"]) for i in group]
        else:
            rs,version=cache[start]["tokens"],cache[start]["version"]
            reuse=len(group) if method!="logit" else 0
        ids,attn,valid=pack(ps,rs,tok.pad_token_id,device)
        labels=ids[:,1:][valid[:,1:]]
        profile_this=profile and step==initial_step
        ctx=(torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True)
             if profile_this else nullcontext())
        with ctx as prof:
            with timer(timing,"teacher"),torch.no_grad():
                if method=="logit":
                    target=torch.load(cache[start]["targets"],map_location="cpu",weights_only=True).to(device)
                else:
                    target=aligned(teacher(ids,attention_mask=attn,use_cache=False).logits,valid)
            with timer(timing,"student_and_loss"):
                # eval mode disables stochastic layers; autograd is enabled for adapters.
                logits=aligned(student(ids,attention_mask=attn,use_cache=False).logits,valid)
                kind="ce" if method in ("sft","sequence") else c["loss_type"]
                loss,rev,ent=objective(logits,target,labels,kind)
            with timer(timing,"backward_update"):
                optim.zero_grad(set_to_none=True)
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(params,c["max_grad_norm"],error_if_nonfinite=True)
                assert norm.item()>0 and all(p.grad is None for p in teacher.parameters())
                optim.step()
        if profile_this:
            prof.export_chrome_trace(str(folder/"cpu-trace.json"))
        n=labels.numel()
        total+=n
        elapsed=time.perf_counter()-tick
        event(folder/"steps.jsonl",dict(step=step+1,rows=group,loss=loss.item(),reverse_kl=rev.item(),
              entropy=ent.item(),grad_norm=norm.item(),tokens=n,tokens_total=total,tokens_s=n/elapsed,
              step_seconds=elapsed,stage_seconds=timing,policy_version=version,generated_sequences=generations,
              cached_sequences_used=reuse,staleness=step-version if isinstance(version,int) else None,
              completion_lengths=list(map(len,rs)),peak_allocated_bytes=torch.npu.max_memory_allocated(),
              peak_reserved_bytes=torch.npu.max_memory_reserved()))
        if method=="opd":
            event(folder/"contexts.jsonl",dict(step=step+1,rows=group,version=version,tokens=rs))
        for k,v in timing.items():
            times[k]=times.get(k,0.)+v
        step+=1
        if step==1 or step%10==0 or step==train_end:
            with timer(times,"checkpoint"):
                ckpt=checkpoint(folder,step,student,optim,dict(tokens=total,cache=cache,current=current))
        del logits,target,loss
        print(method,scale,"step",step,"/",train_end,"tokens",n,"s",round(elapsed,2),flush=True)
    changed=any(not torch.equal(a,b) for a,b in zip(initial,params))
    assert changed and all(p.grad is None for p in teacher.parameters())
    # Prove that adapter deserialization reproduces logits on a fixed real prompt.
    with torch.no_grad(),timer(times,"reload_check"):
        probe=torch.tensor([prompts[train_idx[0]]],device=device)
        before=student(probe,use_cache=False).logits[:,-1].clone()
        reloaded=model(c["student"],device,c,lora=True)
        new_opt=torch.optim.AdamW(trainable(reloaded),lr=c["lr"],foreach=False)
        restored=restore(ckpt,reloaded,new_opt)
        after=reloaded(probe,use_cache=False).logits[:,-1]
        reload_error=(after.float()-before.float()).abs().max().item()
        assert reload_error==0 and restored["step"]==step and new_opt.state
        del reloaded,new_opt
    with timer(times,"evaluation"):
        result=evaluation(student,tok,rows,val_idx,c,folder,step,method)
    dump(folder/"result.json",dict(method=method,scale=scale,completed_steps=step,planned_steps=steps,
         start_step=initial_step,training_tokens=total,new_tokens=total-start_tokens,validation=result,
         checkpoint=ckpt.name,reload_logit_max_error=reload_error,teacher_frozen=True,adapter_changed=changed,
         stage_seconds=times,wall_seconds=time.perf_counter()-start_time,peak_allocated_bytes=torch.npu.max_memory_allocated(),
         peak_reserved_bytes=torch.npu.max_memory_reserved(),trainable_parameters=sum(p.numel() for p in params),
         offline_generated_sequences=len(train_idx) if method in ("frozen","sequence") and not resume else 0))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("method",choices=METHODS)
    p.add_argument("scale",choices=["smoke","pilot"])
    p.add_argument("--config",default="configs/phase1.json")
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--resume",type=Path)
    p.add_argument("--limit",type=int)
    p.add_argument("--profile",action="store_true")
    p.add_argument("--smoke-gate",type=Path)
    args=p.parse_args()
    c=json.loads(Path(args.config).read_text())
    c.update(method=args.method,scale=args.scale)
    if args.scale=="pilot":
        if not args.smoke_gate:
            p.error("Pilot requires a passed matching smoke run")
        gate=passed(args.smoke_gate,args.method+"-smoke")
        expected=dict(c,scale="smoke")
        summary=json.loads((args.smoke_gate/"result.json").read_text())
        if gate["config"]!=expected or summary["completed_steps"]!=summary["planned_steps"]:
            p.error("Incomplete or mismatched smoke run")
    with record(args.method+"-"+args.scale,c) as folder,monitor(folder):
        run_training(folder,c,args.assets.resolve(),args.resume,args.limit,args.profile)


if __name__=="__main__":
    main()
