"""Elapsed time includes interpreter startup and all model loads."""
import os,fcntl,time,signal,subprocess,sys,uuid
from common_ext import *
def main():
    with (D/'device.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lk,h=locked()
        if all(task_path(s,k,j).exists() for s,k in lk['task_order'] for j in (0,96,192)):return
        (D/'batches').mkdir(exist_ok=True)
        ledger=D/'device_budget.jsonl';rec=rows(ledger) if ledger.exists() else []
        assert {r['id'] for r in rec if r['event']=='begin'}=={r['id'] for r in rec if r['event']=='end'}
        left=1800-sum(r['elapsed_s'] for r in rec if r['event']=='end')
        assert left>60;guard()
        attempt=uuid.uuid4().hex[:10]
        start=time.monotonic();deadline=start+left-3
        event(ledger,dict(event='begin',id=attempt,utc_unix=time.time(),remaining_s=left,lock=h))
        proc=None;rc=1;why=''
        try:
            with (D/f'worker-{attempt}.log').open('x') as log:
                proc=subprocess.Popen(['bash','run','worker_ext.py'],cwd=D,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'P4_MONOTONIC_DEADLINE':str(deadline)})
                while proc.poll() is None:
                    guard()
                    if time.monotonic()>=deadline:raise TimeoutError('device wall cap reached')
                    time.sleep(1)
                rc=proc.returncode
        except BaseException as exc:
            why=repr(exc);raise
        finally:
            if proc and proc.poll() is None:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            event(ledger,dict(event='end',id=attempt,elapsed_s=time.monotonic()-start,utc_unix=time.time(),exit=rc,why=why,log=f'worker-{attempt}.log'))
        if rc:sys.exit(rc)
if __name__=='__main__':main()

