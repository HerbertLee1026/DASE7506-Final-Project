from pathlib import Path
import csv,hashlib,json
D=Path(__file__).resolve().parent
P=D.parent.parent
PH=P/'phase2'
def read(p):return json.loads(Path(p).read_text())
def dump(p,data):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(p)
def rows(p):
 with Path(p).open() as f:return [json.loads(x) for x in f if x.strip()]
def append(p,d):
 with Path(p).open('a') as f:f.write(json.dumps(d,ensure_ascii=False)+'\n')
def table(p,rs):
 if rs:
  with Path(p).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def csvs(p):
 with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(b):return hashlib.sha256(b.encode()).hexdigest()
CFG=read(P/'configs/phase1.json')
AS=next((P/'runs').glob('*-assets-*'))
