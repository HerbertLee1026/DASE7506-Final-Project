import fcntl,subprocess,time,uuid,sys,signal,os
from io3 import *
mode=sys.argv[1]
assert mode in ('probe','formal')
with (D/'receipts/device.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 log=D/'receipts/budget.jsonl'
 history=rows(log) if log.exists() else []
 starts={x['id']:x for x in history if x['event']=='start'};ends={x['id']:x for x in history if x['event']=='end'}
 if starts.keys()!=ends.keys():raise SystemExit('Unclosed attempt; reconcile elapsed time before another device call')
 used=sum(x['elapsed_s'] for x in ends.values());remaining=7200-used
 if remaining<180:raise SystemExit('reserve reached')
 job=uuid.uuid4().hex[:12];t=time.monotonic()
 append(log,dict(id=job,event='start',mode=mode,wall=time.time(),remaining_s=remaining))
 code=1
 try:
  result=subprocess.run(['bash','run','device.py',mode,str(remaining-30)],timeout=remaining-10)
  code=result.returncode
 except subprocess.TimeoutExpired:code=124
 finally:append(log,dict(id=job,event='end',mode=mode,wall=time.time(),elapsed_s=time.monotonic()-t,exit=code))
 sys.exit(code)
