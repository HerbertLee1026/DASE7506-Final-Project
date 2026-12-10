"""Re-read every pinned shared input and report checksum or timestamp drift."""
import argparse
from pathlib import Path

from opd.record import dump,record,sha
from scripts.summarize import get


def main():
    p=argparse.ArgumentParser()
    p.add_argument("assets",type=Path)
    args=p.parse_args()
    cfg=get(args.assets/"meta.json")["config"]
    inventory=get(args.assets/"assets.json")
    with record("input-integrity",dict(assets=args.assets.name)) as run:
        mismatches=[]
        checked=0
        for key,files in inventory.items():
            for rel,entry in files.items():
                path=Path(cfg[key])/rel
                if (not path.is_file() or path.stat().st_size!=entry["bytes"] or
                        path.stat().st_mtime_ns!=entry["mtime_ns"] or sha(path)!=entry["sha256"]):
                    mismatches.append(str(path))
                checked+=1
        dump(run/"verification.json",dict(checked=checked,mismatches=mismatches))
        if mismatches:
            raise ValueError("Input content or modification time changed")


if __name__=="__main__":
    main()
