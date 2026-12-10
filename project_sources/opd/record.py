import hashlib
import importlib.metadata as md
import json
import os
import platform
import shlex
import subprocess
import sys
import traceback
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def event(path, value):
    with path.open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def capture(cmd):
    p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return {"returncode": p.returncode, "text": p.stdout}


def software():
    return {d.metadata["Name"]: d.version for d in md.distributions() if d.metadata["Name"]}


def revision():
    from dulwich.repo import Repo
    return Repo(str(ROOT)).head().decode()


@contextmanager
def record(label, cfg):
    run = ROOT / "runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + label + "-" + uuid.uuid4().hex[:8])
    run.mkdir(parents=True, exist_ok=False)
    info = dict(id=run.name, label=label, start=now(), config=cfg, commit=revision(),
                command="bash scripts/run " + shlex.join(sys.orig_argv[2:] if sys.orig_argv[1:2] == ["-u"] else sys.orig_argv[1:]),
                python=sys.version, platform=platform.platform(), dependencies=software(),
                hardware=capture(["npu-smi", "info"]), status="running")
    dump(run / "meta.json", info)
    print("RUN", run, flush=True)
    try:
        yield run
    except BaseException:
        info.update(status="failed", traceback=traceback.format_exc(), end=now())
        raise
    else:
        info.update(status="passed", end=now())
    finally:
        dump(run / "meta.json", info)
