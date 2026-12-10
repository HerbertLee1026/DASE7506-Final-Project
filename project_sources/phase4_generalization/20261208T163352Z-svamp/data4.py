"""Single-file acquisition; offline operation after the receipt is written."""
import os,re,tempfile,sys,urllib.request,urllib.error
from decimal import Decimal
from common4 import *
URL='https://raw.githubusercontent.com/arkilpatel/SVAMP/refs/heads/main/SVAMP.json'
CAP=1024**2
def records(path):
 arr=json.loads(Path(path).read_bytes(),parse_float=Decimal,parse_int=Decimal)
 assert isinstance(arr,list) and len(arr)==1000
 keys={'ID','Body','Question','Answer','Equation','Type'}
 assert all(isinstance(r,dict) and keys<=r.keys() and isinstance(r['ID'],str) and r['ID'].strip() for r in arr)
 assert len({r['ID'] for r in arr})==len(arr)
 return arr
class OnlyRoot(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):raise RuntimeError('unexpected redirect')
def acquire():
 receipt=D/'data_source.json'
 if receipt.exists():
  src=read(receipt);assert sha(src['path'])==src['sha256'];records(src['path']);return
 fetch_log=D/'download.jsonl'
 used=sum(x.get('bytes',0) for x in rows(fetch_log)) if fetch_log.exists() else 0
 if used>=CAP:raise RuntimeError('network byte limit exhausted')
 tmp=D/'SVAMP.json.part'
 if tmp.exists():raise RuntimeError('unreconciled partial download')
 size=0
 with tmp.open('xb') as f:
  req=urllib.request.Request(URL,headers={'Accept-Encoding':'identity','User-Agent':'OPD-SVAMP-audit/1.0'})
  try:
   with urllib.request.build_opener(OnlyRoot).open(req,timeout=25) as response:
    assert response.status==200 and response.geturl()==URL
    declared=response.headers.get('Content-Length');remain=CAP-used
    if declared and int(declared)>remain:raise ValueError('response too large')
    while size<remain:
     chunk=response.read(min(32768,remain-size))
     if not chunk:break
     size+=len(chunk);f.write(chunk)
     event(fetch_log,{'bytes':len(chunk)})
    if size==remain and (not declared or int(declared)!=size):raise ValueError('cannot certify complete body within cap')
    if declared and size!=int(declared):raise ValueError('truncated')
    hdr={k:response.headers.get(k) for k in ('ETag','Last-Modified','Content-Length','Date')}
  except BaseException:
   f.close();tmp.unlink(missing_ok=True);raise
 try:arr=records(tmp)
 except BaseException:tmp.unlink(missing_ok=True);raise
 path=D/'SVAMP.json';tmp.replace(path)
 dump(receipt,dict(path=str(path),source=URL,transport='author repository, individual raw file',ref='main',commit='unknown; content pinned by SHA-256',response_headers=hdr,downloaded_bytes=sum(x['bytes'] for x in rows(fetch_log)),bytes=size,sha256=sha(path),n=len(arr),unique_ids=len({x['ID'] for x in arr}),fields=sorted(arr[0])))
def local(path,source):
 path=Path(path).resolve();arr=records(path)
 assert not (D/'data_source.json').exists()
 dump(D/'data_source.json',dict(path=str(path),source=source,ref='local',sha256=sha(path),bytes=path.stat().st_size,n=len(arr),unique_ids=1000,fields=sorted(arr[0]),downloaded_bytes=0))
if __name__=='__main__':
 if len(sys.argv)==3:local(*sys.argv[1:])
 else:acquire()

