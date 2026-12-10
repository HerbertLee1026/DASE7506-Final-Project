"""Evaluate a local base model or a saved adapter with the fixed validation protocol."""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel

from .data import read_split
from .experiment import check_assets, evaluation
from .model import model, tokenizer
from .record import dump, record


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/phase1.json")
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--scale",choices=["smoke","pilot"],default="pilot")
    p.add_argument("--role",choices=["student","teacher"],default="student")
    p.add_argument("--adapter",type=Path)
    args=p.parse_args()
    c=json.loads(Path(args.config).read_text())
    c.update(scale=args.scale,role=args.role,adapter=str(args.adapter) if args.adapter else None)
    check_assets(args.assets,c)
    if args.adapter and args.role!="student":
        p.error("A student adapter requires --role student")
    with record("evaluate",c) as folder:
        torch.npu.set_device(c["device"])
        device=torch.device("npu",c["device"])
        net=model(c[args.role],device,c)
        if args.adapter:
            net=PeftModel.from_pretrained(net,args.adapter,is_trainable=False).eval()
        tok=tokenizer(c[args.role])
        idx=json.loads((args.assets/"split.json").read_text())["validation_ids"][:c[args.scale]["validation"]]
        dump(folder/"result.json",evaluation(net,tok,read_split(c["dataset"],"train"),idx,c,folder,None,args.role))


if __name__=="__main__":
    main()
