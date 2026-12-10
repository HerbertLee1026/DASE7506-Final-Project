from pathlib import Path
import csv, json, gzip, hashlib, sys, zipfile, importlib.util
D=Path(__file__).resolve().parent
P=D.parent.parent
A=P/'phase3a/20261207T123632Z-gsm8k'
F=P/'phase4_generalization/20261208T163352Z-svamp'
H=P/'phase2'
ZIP=F.parent/'OPD_Phase4_SVAMP_报告材料.zip'
sys.path[:0]=[str(P),str(A),str(F)]
def get(p): return json.loads(p.read_bytes())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(n,v): (D/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def csvs(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
def table(n,rr):
    with (D/n).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def jsrows(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
        for l in f: yield json.loads(l)
def lineout(f,r): f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
def grader_entry(which='original', portable_mode=True):
    """Import actual archived entry with its corresponding scoring module; restore global imports."""
    from unittest.mock import patch
    dest=D/which
    common=module('bundle_common',D/'original/common4.py')
    if portable_mode:
        core=module('bundle_gsm',dest/'portable/gsm_original_core.py')
        with patch.dict(sys.modules,{'gsm_original_core':core}):
            score=module('bundle_score',dest/'portable/scoring.py')
    else:
        score=module('machine_score',dest/'scoring.py')
    with patch.dict(sys.modules,{'scoring':score,'common4':common}):
        return module('archived_grader',D/'original/grading.py').evaluate
def portable(which='original'):
    return grader_entry(which,True)
