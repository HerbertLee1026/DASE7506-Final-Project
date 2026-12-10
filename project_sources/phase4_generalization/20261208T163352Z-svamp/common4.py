from pathlib import Path
import csv,json,gzip,hashlib,os
from decimal import Decimal
D=Path(__file__).resolve().parent
P=D.parent.parent
A=P/'phase3a/20261207T123632Z-gsm8k'
LIMIT=100*1024**2
KEYS=['E0-42']+[f'{m}-{s}' for s in (42,123,2026) for m in ('E6','E5','E2')]
PARENT='d585cd0abf3dbd6f2b7a0a371ca3808e2a80b24b13e99a840b3fd96a9b80211f'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def dump(p,x):
 p=Path(p);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def rows(p):
 with Path(p).open(encoding='utf-8') as f:return [json.loads(x) for x in f if x.strip()]
def csvs(p):
 with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def table(p,r):
 if not r:return
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for a in r for k in a)));w.writeheader();w.writerows(r)
def event(p,x):
 with Path(p).open('a') as f:f.write(json.dumps(x,ensure_ascii=False)+'\n')
def space():
 ps=[D,*D.rglob('*')]
 return {'allocated':sum(p.lstat().st_blocks*512 for p in ps),'logical':sum(p.stat().st_size for p in ps if p.is_file())}
def guard(extra=4*1024**2):
 s=space()
 if max(s.values())+extra>=LIMIT:raise RuntimeError('disk limit approaching: '+str(s))
def gold_decimal(x):
 if isinstance(x,(bool,float)) or x is None:raise ValueError('need exact decimal')
 n=Decimal(str(x))
 if not n.is_finite():raise ValueError('nonfinite')
 if not n:return '0'
 s=format(n,'f')
 return s.rstrip('0').rstrip('.') if '.' in s else s
def user_text(body,question):return body.strip()+'\n'+question.strip()
def compressed_rows(p):
 with gzip.open(p,'rt',encoding='utf-8') as f:return [json.loads(line) for line in f]
def dump_compressed(p,records):
 p=Path(p);tmp=p.with_name(p.name+'.tmp')
 with gzip.open(tmp,'wt',encoding='utf-8',compresslevel=6) as out:
  for x in records:out.write(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n')
 tmp.replace(p)

