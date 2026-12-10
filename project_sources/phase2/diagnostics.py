"""Independent held-out teacher/student distribution comparison and a short device trace."""
import argparse
from pathlib import Path

import torch
import torch_npu
from peft import PeftModel
from opd.data import prompt_ids,read_split
from opd.loss import aligned,pack,objective
from opd.model import tokenizer
from opd.record import dump,event,sha
from opd.experiment import trainable,seed_all
from phase2.engine import assets_model,top_overlap,DEV
from phase2.common import PH,PLAN,CFG,lines,read,split,required,run_record

def main():
    p=argparse.ArgumentParser();p.add_argument("--profile",action="store_true");a=p.parse_args()
    torch.npu.set_device(0)
    ids=split()["validation"][:8]
    baseline=required("baseline","E0",42)
    ref={q["row"]:q["token_ids"][:32] for q in lines(baseline/"predictions.jsonl")}
    fields=dict(validation=ids,context_tokens=[ref[i] for i in ids],baseline=baseline.name,diagnostic_only=True)
    with run_record("diagnosis","all",42,fields) as folder:
        rows=read_split(CFG["dataset"],"train")
        tok=tokenizer(CFG["student"])
        x,mask,v=pack([prompt_ids(tok,CFG["prompt"],rows[i]["question"]) for i in ids],[ref[i] for i in ids],tok.pad_token_id,DEV)
        labels=x[:,1:][v[:,1:]]
        teacher=assets_model("teacher")
        with torch.no_grad():
            t=aligned(teacher(x,attention_mask=mask,use_cache=False).logits,v)
            tl=t.float().log_softmax(-1)
            dump(folder/"teacher.json",dict(entropy=-(tl.exp()*tl).sum(-1).mean().item(),positions=len(t)))
        trained=sorted((PH/"runs").glob("*-train-*/result.json"))
        for result_file in [None]+trained:
            method,seed="E0",42
            student=assets_model("student")
            if result_file:
                r=read(result_file)
                m=read(result_file.parent/"meta.json");method,seed=m["method"],m["seed"]
                ck=result_file.parent/r["checkpoint"]
                assert sha(ck/"adapter_model.safetensors")==r["adapter_sha"]
                student=PeftModel.from_pretrained(student,ck,is_trainable=False).eval()
            with torch.no_grad():
                s=aligned(student(x,attention_mask=mask,use_cache=False).logits,v)
                _,kl,ent=objective(s,t,labels,"reverse_kl")
                event(folder/"distributions.jsonl",dict(method=method,seed=seed,kl=kl.item(),student_entropy=ent.item(),
                      top5_overlap=top_overlap(s,t),positions=len(s),source=result_file.parent.name if result_file else baseline.name))
            if method=="E0":
                # Check the CE-only path against the Phase 1 log-softmax + NLL formulation.
                probe=s[:7].detach().float().requires_grad_()
                loss_a=torch.nn.functional.cross_entropy(probe,labels[:7])
                loss_b=torch.nn.functional.nll_loss(probe.log_softmax(-1),labels[:7])
                grad_a,=torch.autograd.grad(loss_a,probe)
                grad_b,=torch.autograd.grad(loss_b,probe)
                torch.testing.assert_close(loss_a,loss_b,atol=2e-6,rtol=2e-5)
                torch.testing.assert_close(grad_a,grad_b,atol=2e-6,rtol=2e-5)
                dump(folder/"ce_equivalence.json",dict(loss_abs_delta=abs(loss_a.item()-loss_b.item()),
                     grad_max_abs_delta=(grad_a-grad_b).abs().max().item(),positions=len(probe)))
                del probe,grad_a,grad_b
            del student,s
        if a.profile:
            # Profile a reproducible replay of the first actual OPD batch, outside formal timing.
            source=required("train","E6",42)
            r=lines(source/"contexts.jsonl")[0]
            xx,attn,valid=pack([prompt_ids(tok,CFG["prompt"],rows[i]["question"]) for i in r["rows"]],
                               r["tokens"],tok.pad_token_id,DEV)
            seed_all(42)
            student=assets_model("student",True)
            opt=torch.optim.AdamW(trainable(student),lr=CFG["lr"],betas=tuple(CFG["betas"]),eps=CFG["eps"],weight_decay=CFG["weight_decay"],foreach=False)
            prof=torch_npu.profiler
            with prof.profile(activities=[prof.ProfilerActivity.CPU,prof.ProfilerActivity.NPU],
                              schedule=prof.schedule(wait=0,warmup=0,active=1,repeat=1),
                              on_trace_ready=prof.tensorboard_trace_handler(str(folder/"npu-profile"),analyse_flag=False),
                              record_shapes=True) as trace:
                with torch.no_grad():
                    target=aligned(teacher(xx,attention_mask=attn,use_cache=False).logits,valid)
                logits=aligned(student(xx,attention_mask=attn,use_cache=False).logits,valid)
                loss=objective(logits,target,xx[:,1:][valid[:,1:]],"reverse_kl")[0]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable(student),CFG["max_grad_norm"],error_if_nonfinite=True)
                opt.step()
                torch.npu.synchronize()
                trace.step()
            dump(folder/"trace.json",dict(source=source.name,rows=r["rows"],step=1,loss=loss.item(),
                 original_loss=lines(source/"steps.jsonl")[0]["loss"],includes_rollout=False))
if __name__=="__main__":
    main()
