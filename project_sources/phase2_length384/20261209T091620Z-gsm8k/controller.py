"""Single-device serial execution. Technical receipts and resources govern admission."""
from shared import *
import fcntl,subprocess,sys,shutil,uuid,signal,argparse
def elapsed_probe(pid):
 path=Path(f'/proc/{pid}/stat')
 if path.exists():
  start_ticks=int(path.read_text().rsplit(')',1)[1].split()[19]);ticks=os.sysconf('SC_CLK_TCK')
  start=start_ticks/ticks
  while path.exists():
   if time.clock_gettime(time.CLOCK_BOOTTIME)-start>3650:raise RuntimeError('Probe exceeded its job limit')
   time.sleep(1)
  elapsed=time.clock_gettime(time.CLOCK_BOOTTIME)-start
 else:
  raise RuntimeError('Missing probe process start receipt')
 ok=(D/'probe/passed.json').exists()
 dump(D/'probe/device_receipt.json',dict(time=now(),elapsed_s=elapsed,scope='timeout process from kernel start ticks through exit (poll resolution <=1s), imports, both loads, generation, scoring, release',success=ok))
 if not ok:raise RuntimeError('Probe gate failed')
def allocated():
 return sum(x.stat().st_blocks*512 for x in D.rglob('*') if x.is_file() and not x.is_symlink())
def main(pid):
 with (D/'controller.lock').open('a') as fd:
  fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if not (D/'probe/device_receipt.json').exists():elapsed_probe(pid)
  assert read(D/'probe/device_receipt.json')['success']
  cfg=read(D/'config.json');hist=read(D/'historical_models.json');split=read(D/'split.json')
  (D/'runs').mkdir(exist_ok=True)
  for seed in cfg['seeds']:
   for method in cfg['methods_to_train']:
    prefix=f'{method}-384-{seed}';dirs=sorted((D/'runs').glob(prefix+'-*'))
    if any((d/'accepted.json').is_file() for d in dirs):continue
    prev=list(rows(D/'jobs.jsonl')) if (D/'jobs.jsonl').exists() else []
    used=read(D/'probe/device_receipt.json')['elapsed_s']+sum(r['elapsed_s'] for r in prev)
    # Admit by time, disk and technical verification, independently of all scores.
    times=[r['elapsed_s'] for r in prev if r['status']=='passed']
    estimate=1.25*sum(times)/len(times) if times else read(D/'probe/budget.json')['estimated_six_training_eval_seconds']/6
    free=shutil.disk_usage(D).free;disk=allocated()
    gate=dict(time=now(),method=method,seed=seed,used_s=used,remaining_s=36000-used,per_job_s=3600,forecast_s=estimate,free_bytes=free,project_bytes=disk)
    put(D/'gates.jsonl',gate)
    if free<35*2**30 or disk>148*2**30 or min(3600,36000-used)<estimate:raise RuntimeError('Time or disk admission gate: '+str(gate))
    d=D/'runs'/(prefix+'-'+uuid.uuid4().hex[:8]);d.mkdir()
    meta=dict(experiment_id=d.name,method=method,seed=seed,status='running',order=split['order'][str(seed)],validation=split['validation'],initial_expected=hist[f'{method}-{seed}']['initial_adapter'],config_sha=sha(D/'config.json'),base=cfg['base_config']['student'],teacher=cfg['base_config']['teacher'],old_limit=96,new_limit=384,step_count=125,update_batch=8,start=now(),git=cfg['phase2_git'],source_sha={n:sha(D/n) for n in ['shared.py','train384.py','controller.py','run']},command=['bash','run','train384.py',method,str(seed),str(d)])
    dump(d/'effective.json',meta);tick=time.monotonic();status='failed';rc=None;proc=None
    try:
     with (d/'console.log').open('x') as log:
      proc=subprocess.Popen(meta['command'],cwd=D,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
      while proc.poll() is None:
       if time.monotonic()-tick>=min(3600,36000-used)-3:raise TimeoutError('Job budget')
       if shutil.disk_usage(D).free<35*2**30:raise RuntimeError('Free storage below historical floor')
       time.sleep(2)
      rc=proc.wait()
     if rc:raise RuntimeError(f'{d.name} exited {rc}; inspect console.log')
     result=read(d/'result.json');reload=read(d/'reload_outputs.json')
     assert reload['verified_token_identical']==200 and result['steps']==125 and (d/'first_step_passed.json').exists()
     assert len(list(rows(d/'steps.jsonl')))==125 and len(list(rows(d/'contexts.jsonl')))==125 and len(list(rows(d/'predictions.jsonl')))==200
     if method=='E5':assert (d/'fixed_receipt.json').exists()
     status='passed';dump(d/'accepted.json',dict(id=d.name,at=now(),step=125,adapter=result['adapter_sha'],reload_verified=200))
    finally:
     if proc is not None and proc.poll() is None:os.killpg(proc.pid,signal.SIGKILL);rc=proc.wait()
     receipt=dict(id=d.name,stage='train',method=method,seed=seed,status=status,elapsed_s=time.monotonic()-tick,returncode=rc,end=now(),path=str(d))
     put(D/'jobs.jsonl',receipt);dump(d/'receipt.json',receipt)
    print(status,d.name,flush=True)
  dump(D/'matrix_complete.json',dict(completed=now(),jobs=6))
if __name__=='__main__':
 arg=argparse.ArgumentParser();arg.add_argument('--probe-timeout-pid',type=int);a=arg.parse_args();main(a.probe_timeout_pid)

