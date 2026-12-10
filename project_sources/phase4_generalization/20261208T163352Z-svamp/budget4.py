import fcntl,signal,subprocess,sys,time,uuid
from common4 import *
def main():
 log=D/'device_budget.jsonl'
 with (D/'device.lock').open('a') as fd:
  fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  locks=read(D/'lock.json');assert sha(D/'lock.json')==(D/'lock.sha256').read_text().strip()
  f=D/'svamp_predictions.jsonl.gz';data=compressed_rows(f) if f.exists() else []
  if data:
   assert all(q['lock']==sha(D/'lock.json') for q in data)
   targets={(k,i) for k,s in read(D/'models.json').items() if s['available'] for i in locks['sample_ids']}
   if {(q['instance'],q['id']) for q in data}==targets and len(data)==len(targets):print('already complete');return
  receipts=rows(log) if log.exists() else []
  starts={q['id'] for q in receipts if q['event']=='begin'};ends={q['id'] for q in receipts if q['event']=='end'}
  if starts!=ends:raise SystemExit('unclosed budget receipt; reconcile before retry')
  used=sum(q['elapsed_s'] for q in receipts if q['event']=='end');left=1800-used
  if left<75:raise SystemExit('budget reserve reached')
  est=read(D/'preflight.json');assert est['estimate_s']<1800;guard()
  key=uuid.uuid4().hex[:10];tick=time.monotonic();end=tick+left-8;proc=None;code=1;reason=None
  event(log,dict(event='begin',id=key,wall=time.time(),remaining_s=left))
  try:
   with (D/f'worker-{key}.log').open('x') as fp:
    proc=subprocess.Popen(['bash','run','worker.py'],stdout=fp,stderr=subprocess.STDOUT,env={**os.environ,'P4_MONOTONIC_DEADLINE':str(end)},start_new_session=True)
    while proc.poll() is None:
     try:guard()
     except RuntimeError as exc:reason=str(exc);break
     if time.monotonic()>end:reason='wall budget watchdog';break
     time.sleep(.5)
    if proc.poll() is None:os.killpg(proc.pid,signal.SIGKILL)
    code=proc.wait()
  finally:
   if proc and proc.poll() is None:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
   event(log,dict(event='end',id=key,elapsed_s=time.monotonic()-tick,exit=code,why=reason,log=f'worker-{key}.log'))
  sys.exit(code)
if __name__=='__main__':main()

