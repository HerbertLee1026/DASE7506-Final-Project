import argparse
import json
import os
import platform
from pathlib import Path

import torch
import torch_npu

from .data import answer, prompt_ids, read_split, split_ids
from .model import model, tokenizer
from .record import ROOT, capture, dump, record, sha


def verify_environment(run, c):
    torch.npu.set_device(c["device"])
    dev = torch.device("npu", c["device"])
    x = torch.ones((8, 8), dtype=torch.bfloat16, device=dev, requires_grad=True)
    (x @ x).sum().backward()
    assert x.grad.eq(16).all().item()
    cg = Path("/sys/fs/cgroup")
    values = {p: (cg / p).read_text().strip() for p in ["cpu/cpu.cfs_quota_us","cpu/cpu.cfs_period_us",
               "memory/memory.limit_in_bytes","cpuset/cpuset.cpus"] if (cg / p).exists()}
    dump(run / "environment.json", dict(os=platform.freedesktop_os_release(), cgroup=values,
         affinity=len(os.sched_getaffinity(0)), device_count=torch.npu.device_count(),
         selected=c["device"], device_name=torch.npu.get_device_name(dev),
         properties=str(torch.npu.get_device_properties(dev)), torch=torch.__version__, torch_npu=torch_npu.__version__,
         bf16_gradient=x.grad[0,0].item(), driver=Path("/usr/local/Ascend/driver/version.info").read_text(),
         cann=str(Path("/usr/local/Ascend/cann").resolve()), board=capture(["npu-smi","info","-t","board","-i","4"])["text"]))


def assets(run, c):
    inventory = {}
    for key in ("student", "teacher", "dataset"):
        root = Path(c[key])
        if key == "dataset":
            paths = [p for p in root.rglob("*") if p.is_file()]
        else:
            paths = [p for p in root.iterdir() if p.is_file() and p.suffix in {".json",".txt",".py",".safetensors",".bin"}]
        inventory[key] = {str(p.relative_to(root)): {"bytes":p.stat().st_size,"mtime_ns":p.stat().st_mtime_ns,"sha256":sha(p)}
                          for p in sorted(paths)}
    dump(run / "assets.json", inventory)
    train, test = [read_split(c["dataset"], s) for s in ("train","test")]
    assert (len(train), len(test)) == (7473,1319)
    assert all(answer(r["answer"]) is not None for r in train + test)
    ids = split_ids(len(train), c["seed"])
    assert set(ids["validation"]).isdisjoint(ids["train"])
    dump(run / "split.json", dict(train_ids=ids["train"],validation_ids=ids["validation"],official_test_size=len(test)))
    ts, tt = [tokenizer(c[k]) for k in ("student","teacher")]
    assert ts.get_vocab() == tt.get_vocab()
    assert ts.special_tokens_map == tt.special_tokens_map and ts.all_special_ids == tt.all_special_ids
    assert ts.backend_tokenizer.to_str() == tt.backend_tokenizer.to_str()
    assert ts.chat_template == tt.chat_template
    p = prompt_ids(ts,c["prompt"],train[ids["train"][0]]["question"])
    assert p == prompt_ids(tt,c["prompt"],train[ids["train"][0]]["question"])
    device = torch.device("npu",c["device"])
    torch.npu.set_device(device)
    details = {}
    eos = []
    for k in ("student","teacher"):
        net = model(c[k],device,c)
        with torch.no_grad():
            out = net(torch.tensor([p],device=device),use_cache=False).logits
        assert out.dtype == torch.bfloat16 and out.isfinite().all().item()
        eos.append(net.generation_config.eos_token_id)
        details[k] = dict(width=out.shape[-1], shape=list(out.shape),dtype=str(out.dtype),
                          class_name=type(net).__name__,bos=net.config.bos_token_id,eos=net.config.eos_token_id,
                          generation_eos=net.generation_config.eos_token_id,pad=net.generation_config.pad_token_id)
        del net, out
    assert details["student"] == details["teacher"] and details["student"]["width"] > max(ts.get_vocab().values())
    dump(run / "compatibility.json",dict(models=details, vocab_ids=len(ts),special_ids=ts.all_special_ids, prompt_ids=p,
         train=len(train),test=len(test),gold_answers_parseable=True,chat_template_equal=True))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["environment","assets"])
    parser.add_argument("--config",default="configs/phase1.json")
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    with record(args.stage,cfg) as folder:
        if args.stage == "environment":
            verify_environment(folder,cfg)
        else:
            assets(folder,cfg)
