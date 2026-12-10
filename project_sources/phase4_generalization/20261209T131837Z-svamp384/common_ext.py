from pathlib import Path
import sys
D=Path(__file__).resolve().parent
P=D.parents[1]
O=P/'phase4_generalization/20261208T163352Z-svamp'
A=P/'phase3a/20261207T123632Z-gsm8k'
H=P/'phase2_length384/20261209T091620Z-gsm8k'
V=P/'phase3ab_length384/20261209T125827Z-gsm8k'
sys.path[:0]=[str(O),str(A),str(P)]
from common4 import read,sha,digest,dump,rows,csvs,table,event,gold_decimal,user_text,compressed_rows,dump_compressed
PARENT='d585cd0abf3dbd6f2b7a0a371ca3808e2a80b24b13e99a840b3fd96a9b80211f'
SEEDS=(42,123,2026)
METRICS=('gsm_original','explicit')
OLD_LOCK='2d983018479abe0e15da63a72e1d38e086fc547c3045ea4dd16d91444a48c535'
MODELS=['E0-0-42']+[f'{g}-{s}' for s in SEEDS for g in ['E6-384','E6-96','E5-384','E2-0']]
def usage():
    import os
    stat=[D.stat()]
    for root,dirs,files in os.walk(D):
        for n in dirs+files:
            try:stat.append((Path(root)/n).lstat())
            except FileNotFoundError:pass
    return dict(allocated=sum(v.st_blocks*512 for v in stat),logical=sum(v.st_size for v in stat))
def guard():
    if max(usage().values())+4*2**20>=100*2**20: raise RuntimeError('100 MiB storage budget')
def task_path(split,key,offset):
    return D/'batches'/f'{split}_{key}_{offset:03d}.jsonl.gz'
def locked():
    lk=read(D/'lock.json'); h=sha(D/'lock.json')
    assert h==(D/'lock.sha256').read_text().strip() and lk['parent_sha']==PARENT
    for location,val in lk['files'].items(): assert sha(D/location)==val,location
    for location,val in lk['external_files'].items(): assert sha(location)==val,location
    return lk,h

