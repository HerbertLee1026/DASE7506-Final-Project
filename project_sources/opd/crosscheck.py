"""Check shifted real-model logits and compare NPU KL gradients against CPU float64."""
import argparse
import json
from pathlib import Path

import torch
import torch_npu

from .data import gold_ids,prompt_ids,read_split
from .experiment import check_assets
from .loss import aligned,objective,pack
from .model import model,tokenizer
from .record import dump,record


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/phase1.json")
    p.add_argument("--assets",type=Path,required=True)
    args=p.parse_args()
    c=json.loads(Path(args.config).read_text())
    check_assets(args.assets,c)
    with record("numerics",c) as folder:
        dev=torch.device("npu",c["device"])
        torch.npu.set_device(dev)
        tok=tokenizer(c["student"])
        rows=read_split(c["dataset"],"train")
        idx=json.loads((args.assets/"split.json").read_text())["train_ids"][:2]
        ps=[prompt_ids(tok,c["prompt"],rows[i]["question"]) for i in idx]
        rs=[gold_ids(tok,rows[i]["answer"])[:i+3] for i in range(2)]
        ids,attn,valid=pack(ps,rs,tok.pad_token_id,dev)
        heads=[]
        checks={}
        for key in ("student","teacher"):
            net=model(c[key],dev,c)
            with torch.no_grad():
                full=net(ids,attention_mask=attn,use_cache=False).logits
                pooled=aligned(full,valid)
                # Predict the first supervised token using only its prompt; compare both rows.
                deltas=[]
                tops=[]
                for j,prompt in enumerate(ps):
                    prefix=net(torch.tensor([prompt],device=dev),use_cache=False).logits[0,-1].float()
                    packed=full[j,len(prompt)-1].float()
                    deltas.append((prefix-packed).abs().max().item())
                    tops.append(prefix.argmax().item()==packed.argmax().item())
                # Hold the BF16 matrix shapes fixed and change every future token.
                altered=ids.clone()
                for j,prompt in enumerate(ps):
                    altered[j,len(prompt):]=tok.eos_token_id
                perturbed=net(altered,attention_mask=attn,use_cache=False).logits
                causal_delta=max((full[j,len(p)-1].float()-perturbed[j,len(p)-1].float()).abs().max().item()
                                 for j,p in enumerate(ps))
            heads.append(pooled.detach())
            checks[key]={"prefix_top1_equal":tops,"prefix_logit_max_abs_delta":deltas,
                         "fixed_shape_future_perturbation_max_delta":causal_delta}
            assert all(tops) and causal_delta==0
            del net,full
        s=heads[0].float().requires_grad_()
        t=heads[1]
        profiler=torch_npu.profiler
        with profiler.profile(activities=[profiler.ProfilerActivity.CPU,profiler.ProfilerActivity.NPU],
                              schedule=profiler.schedule(wait=0,warmup=0,active=1,repeat=1),
                              on_trace_ready=profiler.tensorboard_trace_handler(str(folder/"npu-profile"),analyse_flag=False),
                              record_shapes=True) as trace:
            loss=objective(s,t,ids[:,1:][valid[:,1:]],"reverse_kl")[0]
            grad,=torch.autograd.grad(loss,s)
            torch.npu.synchronize()
            trace.step()
        source=s.detach().cpu().double().requires_grad_()
        target=t.cpu().double()
        ls,lt=source.log_softmax(-1),target.log_softmax(-1)
        ref=torch.sum(ls.exp()*(ls-lt),-1).mean()
        ref_grad,=torch.autograd.grad(ref,source)
        diff=(grad.cpu().double()-ref_grad).abs()
        torch.testing.assert_close(grad.cpu().double(),ref_grad,rtol=2e-4,atol=2e-6)
        torch.testing.assert_close(loss.cpu().double(),ref,rtol=2e-4,atol=2e-6)
        dump(folder/"numerics.json",dict(rows=idx,checks=checks,loss_npu=loss.item(),loss_cpu_fp64=ref.item(),
             loss_abs_delta=abs(loss.item()-ref.item()),gradient_abs_max=diff.max().item(),valid_tokens=len(source),
             atol=2e-6,rtol=2e-4))


if __name__=="__main__":
    main()
