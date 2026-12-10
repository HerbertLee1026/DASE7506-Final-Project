import argparse
import hashlib
import math
import random
import shutil
import time
from pathlib import Path

import torch
from peft import PeftModel
from torch.nn import functional as F

from opd.data import answer,gold_ids,prompt_ids,read_split
from opd.experiment import checkpoint,restore,seed_all,trainable
from opd.loss import aligned,objective,pack
from opd.model import model,tokenizer,generate
from opd.record import ROOT,dump,event,sha
from phase2.common import PH,PLAN,CFG,ASSETS,read,lines,order,split,stage,run_record,required,check_assets,digest

DEV=torch.device("npu",0)
OLD_E3=ROOT/"runs/20261205T135454Z-sequence-pilot-998da8ec"


def groups(ids,n):
    for i in range(0,len(ids),n):
        yield ids[i:i+n]


def assets_model(role,lora=False):
    return model(CFG[role],DEV,CFG,lora=lora)


def state_digest(net):
    h=hashlib.sha256()
    for name,p in net.named_parameters():
        if p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def grade(net,tok,rows,idx,f,limit,batch):
    tick=time.perf_counter()
    for pos,g in enumerate(groups(idx,batch)):
        with stage(f,"evaluation",pos):
            ps=[prompt_ids(tok,CFG["prompt"],rows[i]["question"]) for i in g]
            outputs=generate(net,ps,tok.pad_token_id,net.generation_config.eos_token_id,limit,False)
            for i,ids in zip(g,outputs,strict=True):
                text=tok.decode(ids,skip_special_tokens=True)
                guessed,reference=answer(text),answer(rows[i]["answer"])
                if reference is None: raise ValueError(f"Invalid gold at {i}")
                event(f/"predictions.jsonl",dict(row=i,raw=text,token_ids=ids,question=rows[i]["question"],gold=reference,
                      answer=guessed,correct=guessed==reference,length=len(ids),hit_cap=len(ids)==limit,
                      stopped_on_eos=ids[-1] in net.generation_config.eos_token_id))
        print("eval",pos+1,"rows",min((pos+1)*batch,len(idx)),"/",len(idx),flush=True)
    preds=lines(f/"predictions.jsonl")
    assert [p["row"] for p in preds]==idx
    return dict(correct=sum(p["correct"] for p in preds),parsed=sum(p["answer"] is not None for p in preds),
                hit_cap=sum(p["hit_cap"] for p in preds),n=len(idx),seconds=time.perf_counter()-tick)


def draw(net,ps,tok,seed,step):
    torch.npu.manual_seed(seed*100000+step)
    return generate(net,ps,tok.pad_token_id,net.generation_config.eos_token_id,PLAN["rollout_max"],True)


def get_contexts(source,train):
    records=lines(source/"contexts.jsonl")
    assert [i for r in records for i in r["rows"]]==train
    return {i:s for r in records for i,s in zip(r["rows"],r["tokens"],strict=True)}


def top_overlap(a,b):
    x=a.topk(5,dim=-1).indices
    y=b.topk(5,dim=-1).indices
    return (x[:,:,None]==y[:,None,:]).any(-1).float().mean().item()


def train(f,method,seed,train_ids,val_ids,pilot,source):
    load_start=time.perf_counter()
    tok=tokenizer(CFG["student"])
    rows=read_split(CFG["dataset"],"train")
    seed_all(seed)
    student=assets_model("student",True)
    teacher=assets_model("teacher") if method!="E2" else None
    params=trainable(student)
    start_digest=state_digest(student)
    optim=torch.optim.AdamW(params,lr=CFG["lr"],betas=tuple(CFG["betas"]),eps=CFG["eps"],weight_decay=CFG["weight_decay"],foreach=False)
    if teacher: assert all(not p.requires_grad for p in teacher.parameters())
    if not pilot:
        for other in (PH/"runs").glob(f"*-train-*-{seed}-*/result.json"):
            assert read(other)["initial_adapter"]==start_digest
    torch.npu.synchronize()
    load_s=time.perf_counter()-load_start
    start=time.perf_counter()
    with stage(f,"data",0):
        prompts={i:prompt_ids(tok,CFG["prompt"],rows[i]["question"]) for i in train_ids}
        cache=get_contexts(source,train_ids) if source else {}
    if method in ("E3","E5"):
        gen=teacher if method=="E3" else student
        for j,g in enumerate(groups(train_ids,8)):
            with stage(f,"fixed_generation",j+1):
                rr=draw(gen,[prompts[i] for i in g],tok,seed,j)
                cache.update(zip(g,rr,strict=True))
                event(f/"contexts.jsonl",dict(rows=g,tokens=rr,version="teacher" if method=="E3" else 0,step=j+1))
    if method=="E4":
        for j,g in enumerate(groups(train_ids,8)):
            with stage(f,"offline_teacher",j+1),torch.no_grad():
                ids,attn,v=pack([prompts[i] for i in g],[cache[i] for i in g],tok.pad_token_id,DEV)
                target=aligned(teacher(ids,attention_mask=attn,use_cache=False).logits,v)
            with stage(f,"target_write",j+1):
                torch.save(target.cpu(),f/f"target-{j}.pt")
                if j==0:
                    restored=torch.load(f/f"target-{j}.pt",weights_only=True,map_location="cpu").to(DEV)
                    assert torch.equal(target,restored)
                    del restored
            del target
    total=0
    for j,g in enumerate(groups(train_ids,8)):
        step=j+1
        with stage(f,"data",step):
            ps=[prompts[i] for i in g]
            rs=[gold_ids(tok,rows[i]["answer"]) for i in g] if method=="E2" else [cache[i] for i in g] if method!="E6" else []
        if method=="E6":
            with stage(f,"online_generation",step):
                rs=draw(student,ps,tok,seed,j)
                event(f/"contexts.jsonl",dict(rows=g,tokens=rs,version=j,step=step))
        with stage(f,"data",step):
            ids,attn,valid=pack(ps,rs,tok.pad_token_id,DEV)
            labels=ids[:,1:][valid[:,1:]]
        target=None
        if method=="E4":
            with stage(f,"target_read",step):
                target=torch.load(f/f"target-{j}.pt",weights_only=True,map_location="cpu").to(DEV)
        elif method in ("E5","E6"):
            with stage(f,"teacher_forward",step),torch.no_grad():
                target=aligned(teacher(ids,attention_mask=attn,use_cache=False).logits,valid)
        with stage(f,"student_forward",step):
            s=aligned(student(ids,attention_mask=attn,use_cache=False).logits,valid)
            assert s.device.type=="npu" and s.dtype==torch.bfloat16
        with stage(f,"loss",step):
            if target is None:
                loss=F.cross_entropy(s.float(),labels)
                kl=entropy=overlap=None
            else:
                assert target.device==s.device and not target.requires_grad
                loss,rev,ent=objective(s,target,labels,"reverse_kl")
                kl,entropy=rev.item(),ent.item()
                with torch.no_grad():
                    overlap=top_overlap(s[::16],target[::16])
        with stage(f,"backward",step):
            optim.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,CFG["max_grad_norm"],error_if_nonfinite=True).item()
            if not (math.isfinite(loss.item()) and norm>0): raise ArithmeticError("Invalid optimization signal")
        with stage(f,"optimizer",step):
            optim.step()
        if teacher: assert all(p.grad is None for p in teacher.parameters())
        n=labels.numel()
        total+=n
        event(f/"steps.jsonl",dict(step=step,rows=g,loss=loss.item(),grad_norm=norm,kl=kl,entropy=entropy,top5_overlap=overlap,
            tokens=n,prompt_tokens=sum(map(len,ps)),padded_slots=ids.numel(),allocated_tokens=sum(map(len,ps))+n,
            lengths=list(map(len,rs)),policy_version=j if method=="E6" else 0 if method=="E5" else "teacher" if method in ("E3","E4") else None,
            policy_age=0 if method=="E6" else j if method=="E5" else None,reused_across_updates=0))
        del s,target,loss
        if step%25==0 or step==math.ceil(len(train_ids)/8):
            with stage(f,"checkpoint",step):
                ck=checkpoint(f,step,student,optim,dict(tokens=total,order=train_ids,source=str(source) if source else None))
            print("update",step,"tokens",total,flush=True)
    physical=time.perf_counter()-start
    assert state_digest(student)!=start_digest
    with torch.no_grad(),stage(f,"reload",step):
        probe=torch.tensor([ps[0]],device=DEV)
        before=student(probe,use_cache=False).logits[:,-1]
        fresh=assets_model("student",True)
        other=torch.optim.AdamW(trainable(fresh),lr=CFG["lr"],foreach=False)
        state=restore(ck,fresh,other)
        delta=(fresh(probe,use_cache=False).logits[:,-1].float()-before.float()).abs().max().item()
        assert delta==0 and state["step"]==step and other.state
        del fresh,other
    # Free teacher before evaluation, which has an independent batch size.
    del teacher
    torch.npu.empty_cache()
    val=grade(student,tok,rows,val_ids,f,192 if pilot else PLAN["eval_max"],8 if pilot else PLAN["eval_batch"])
    metrics=lines(f/"timing.jsonl")
    if method=="E4":
        shared=read(source/"result.json")["stage_seconds"]["offline_preparation"] if pilot else sum(r["seconds"] for r in lines(source/"timing.jsonl") if r["stage"]=="fixed_generation")
    else:
        shared=0.
    if method=="E4":
        trajectory_hash=sha(source/"contexts.jsonl")
    elif method!="E2":
        trajectory_hash=sha(f/"contexts.jsonl")
    else:
        trajectory_hash=None
    dump(f/"result.json",dict(validation=val,steps=step,train_tokens=total,rollout_tokens=0 if method=="E2" else total,
        physical_train_s=physical,shared_generation_s=shared,standalone_train_s=physical+shared,load_s=load_s,
        peak_train_b=max(r["peak_allocated"] for r in metrics if r["stage"] not in ("reload","evaluation")),
        initial_adapter=start_digest,checkpoint=ck.name,adapter_sha=sha(ck/"adapter_model.safetensors"),reload_delta=delta,
        trajectory_hash=trajectory_hash,source_id=source.name if source else None))


def evaluate(f,method,seed,ids,is_test,parent):
    rows=read_split(CFG["dataset"],"test" if is_test else "train")
    tok=tokenizer(CFG["student"])
    net=assets_model("teacher" if method=="E1" else "student")
    if parent:
        result=read(parent/"result.json")
        ck=parent/result["checkpoint"]
        assert sha(ck/"adapter_model.safetensors")==result["adapter_sha"]
        net=PeftModel.from_pretrained(net,ck,is_trainable=False).eval()
    res=grade(net,tok,rows,ids,f,PLAN["eval_max"],PLAN["eval_batch"])
    dump(f/"result.json",dict(evaluation=res,parent=parent.name if parent else None))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["pilot","baseline","train","test"])
    p.add_argument("method",choices=[f"E{i}" for i in range(7)])
    p.add_argument("seed",type=int)
    a=p.parse_args()
    torch.npu.set_device(0)
    check_assets()
    s=split()
    assert len(set(s["train"]))==1000 and len(set(s["validation"]))==200 and not set(s["train"]).intersection(s["validation"])
    training=a.stage in ("pilot","train")
    pilot=a.stage=="pilot"
    if training and a.method in ("E0","E1") or a.stage=="baseline" and a.method not in ("E0","E1"):
        p.error("Invalid stage/method pair")
    if pilot and (a.seed!=43127 or a.method!="E4"): p.error("Only the missing E4 pilot is authorized here")
    tr=s["train"][:200] if pilot else order(a.seed) if training else []
    ev=s["test"] if a.stage=="test" else s["validation"][:32] if pilot else s["validation"]
    source=(OLD_E3 if pilot else required("train","E3",a.seed)) if a.method=="E4" and training else None
    parent=required("train",a.method,a.seed) if a.stage=="test" and a.method not in ("E0","E1") else None
    if a.stage=="test":
        lock=read(PH/"locks/test.json")
        key=f"{a.method}-{a.seed}"
        expected=read(parent/"result.json")["adapter_sha"] if parent else read(ASSETS/"assets.json")["teacher" if a.method=="E1" else "student"]["model.safetensors"]["sha256"]
        assert lock["checkpoints"][key]==expected and lock["protocol"]==sha(PH/"phase2_experiment_plan.yaml") and lock["test_ids"]==ev
    inputs=dict(train=tr,evaluate=ev,eval_split="test" if a.stage=="test" else "train:validation",
                trajectory_source=source.name if source else None,parent=parent.name if parent else None,
                eval_max=192 if pilot else PLAN["eval_max"],eval_batch=8 if pilot else PLAN["eval_batch"],
                model_pair="P2-Q05-Q15",accumulation=1,microbatch=8,rollout_batch=8,split_sha=digest(s))
    with run_record(a.stage,a.method,a.seed,inputs) as f:
        if training: train(f,a.method,a.seed,tr,ev,pilot,source)
        else: evaluate(f,a.method,a.seed,ev,a.stage=="test",parent)


if __name__=="__main__":
    main()
