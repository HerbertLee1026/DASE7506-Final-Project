"""Sequential evidence gates. Each invocation creates new run and console artifacts."""
import argparse
import json
import subprocess
import uuid
from pathlib import Path

from opd.record import ROOT, dump, now

def run(name,*args):
    folder=ROOT/"reports"/("console-"+name+"-"+uuid.uuid4().hex[:9])
    folder.mkdir()
    cmd=["bash","scripts/run",*map(str,args)]
    with (folder/"stdout.log").open("w") as log:
        result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    text=(folder/"stdout.log").read_text()
    dump(folder/"exit.json",dict(command=cmd,returncode=result.returncode,ended=now()))
    if result.returncode:
        raise RuntimeError(str(folder)+"\n"+text[-2400:])
    ids=[Path(line[4:]) for line in text.splitlines() if line.startswith("RUN ")]
    print(name,ids[-1] if ids else folder,flush=True)
    return ids[-1] if ids else folder


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/phase1.json")
    p.add_argument("--from-sft-smoke",type=Path,help="Reuse a completed real SFT smoke and its asset manifest")
    args=p.parse_args()
    if args.from_sft_smoke:
        sft=args.from_sft_smoke
        metadata=json.loads((sft/"meta.json").read_text())
        result=json.loads((sft/"result.json").read_text())
        expected=dict(json.loads(Path(args.config).read_text()),scale="smoke",method="sft")
        assert metadata["status"]=="passed" and metadata["config"]==expected
        assert result["completed_steps"]==result["planned_steps"]
        assets=ROOT/"runs"/json.loads((sft/"inputs.json").read_text())["assets"]
    else:
        run("environment","-m","opd.validate","environment","--config",args.config)
        assets=run("assets","-m","opd.validate","assets","--config",args.config)
    run("tests","-m","unittest","discover","-s","tests","-v")
    run("numerics","-m","opd.crosscheck","--assets",assets,"--config",args.config)
    def train(method,scale,*extra):
        return run(method+"-"+scale,"-m","opd.experiment",method,scale,"--config",args.config,"--assets",assets,*extra)
    smoke={}
    smoke["sft"]=args.from_sft_smoke or train("sft","smoke")
    single=train("opd","smoke","--limit","1","--profile")
    smoke["opd"]=train("opd","smoke","--resume",single/"checkpoint-1")
    continuous=train("opd","smoke")
    run("compare-resume","scripts/check_resume.py",continuous,smoke["opd"])
    for method in ("sequence","logit","frozen"):
        smoke[method]=train(method,"smoke")
    for method in ("opd","sft","sequence","logit","frozen"):
        train(method,"pilot","--smoke-gate",smoke[method])
    run("input-integrity","scripts/verify_inputs.py",assets)
    run("summarize","scripts/summarize.py",ROOT/"reports"/("summary-"+uuid.uuid4().hex[:9]+".csv"))


if __name__=="__main__":
    main()
