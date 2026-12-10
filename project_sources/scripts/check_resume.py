"""Compare two paired two-step OPD runs, including sampled tokens and adapter state."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from opd.record import record
from scripts.summarize import get,records


def main():
    p=argparse.ArgumentParser()
    p.add_argument("continuous",type=Path)
    p.add_argument("resumed",type=Path)
    a=p.parse_args()
    paths=[a.continuous,a.resumed]
    meta=[get(x/"meta.json") for x in paths]
    assert all(m["status"]=="passed" for m in meta) and meta[0]["config"]==meta[1]["config"]
    with record("compare-resume",dict(runs=[p.name for p in paths])) as out:
        final=[get(p/"result.json") for p in paths]
        assert final[0]["start_step"]==0 and final[1]["start_step"]==1
        previous=Path(get(paths[1]/"inputs.json")["resume"]).parent
        contexts=[records(paths[0]/"contexts.jsonl"),records(previous/"contexts.jsonl")+records(paths[1]/"contexts.jsonl")]
        adapters=[load_file(str(p/info["checkpoint"]/"adapter_model.safetensors")) for p,info in zip(paths,final)]
        assert adapters[0].keys()==adapters[1].keys()
        delta=max((v-adapters[1][k]).abs().max().item() for k,v in adapters[0].items())
        metrics=dict(identical_rollouts=contexts[0]==contexts[1],adapter_max_abs_delta=delta,
                     eval_identical=records(paths[0]/"predictions.jsonl")==records(paths[1]/"predictions.jsonl"))
        (out/"comparison.json").write_text(json.dumps(metrics,indent=2))
        print(metrics)
        assert metrics["identical_rollouts"] and delta<=1e-6 and metrics["eval_identical"]


if __name__=="__main__":
    main()
