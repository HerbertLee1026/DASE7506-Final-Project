import csv, json, gzip, hashlib, time, os
from pathlib import Path
D=Path(__file__).resolve().parent
P=D.parent.parent
H=P/'phase2'; A=P/'phase3a/20261207T123632Z-gsm8k'
AUD=P/'audit_scoring/20261209T082508Z-e6'
LOCK='d585cd0abf3dbd6f2b7a0a371ca3808e2a80b24b13e99a840b3fd96a9b80211f'
COL=('gsm_original','explicit','historical')
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,obj):
 p=Path(p);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def rows(p):
 with (gzip.open(p,'rt') if Path(p).suffix=='.gz' else open(p)) as f:
  for line in f:yield json.loads(line)
def csvs(p):
 with open(p,newline='') as f:return list(csv.DictReader(f))
def table(p,rs):
 with open(p,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def put(p,obj):
 with open(p,'a') as f:f.write(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n')
def docs(data,ids):
 import pyarrow as pa
 root=Path(data)/'train'; blocks=[]
 for entry in read(root/'state.json')['_data_files']:
  with pa.memory_map(str(root/entry['filename']),'r') as stream:blocks.append(pa.ipc.open_stream(stream).read_all())
 return dict(zip(ids,pa.concat_tables(blocks).take(ids).to_pylist(),strict=True))
def marks(text,gold):
 from scoring import score
 sc=score(text,gold);return {c:{f:sc[c][f] for f in ('value','fragment','reference','correct')} for c in COL}
def now():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())

