"""Wait for the active controller, then create the independent trace and tables."""
import fcntl
import json
import subprocess
import uuid
from pathlib import Path

phase=Path(__file__).resolve().parent
root=phase.parent

def call(module,*args):
    output=phase/"logs"/(module.rsplit(".",1)[-1]+"-"+uuid.uuid4().hex[:8]+".log")
    with output.open("x") as stream:
        subprocess.run(["bash","scripts/run","-m",module,*args],cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
    print(output.name,flush=True)

def main():
    with (phase/"locks/controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        meta=[json.loads(p.read_text()) for p in (phase/"runs").glob("*/meta.json")]
        done=[m for m in meta if m["stage"]=="test" and m["status"]=="passed"]
        if len(done)!=17:
            raise SystemExit(f"Formal test completion gate: {len(done)}/17")
        if not any(m["stage"]=="diagnosis" and m["status"]=="passed" for m in meta):
            call("phase2.diagnostics","--profile")
        call("phase2.analysis")

if __name__=="__main__":
    main()
