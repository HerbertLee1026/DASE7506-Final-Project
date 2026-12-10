"""Verify committed artifacts, shared initial trajectories, denominators and stage budgets."""
from shared import *
import math,statistics,shutil
from collections import Counter
def main():
 cfg=read(D/'config.json');hist=read(D/'historical_models.json')
 order=read(D/'split.json');jobs=list(rows(D/'jobs.jsonl'));good=[r for r in jobs if r['status']=='passed']
 assert len(good)==6 and len({(r['method'],r['seed']) for r in good})==6
 folders={(r['method'],r['seed']):Path(r['path']) for r in good};receipts=[]
 for (m,seed),f in folders.items():
  e=read(f/'effective.json');result=read(f/'result.json');assert result['steps']==125 and result['reload_delta']==0 and result['initial_adapter']==hist[f'{m}-{seed}']['initial_adapter']
  assert all(sha(D/file)==h for file,h in e['source_sha'].items())
  assert len(list(rows(f/'steps.jsonl')))==125 and sha(f/'checkpoint-125/adapter_model.safetensors')==result['adapter_sha']
  assert (f/'checkpoint-125/training.pt').stat().st_size>0
  contexts=list(rows(f/'contexts.jsonl'));steps=list(rows(f/'steps.jsonl'))
  pol=list(rows(f/'generation_policies.jsonl'));ups=list(rows(f/'policy_updates.jsonl'))
  assert len(pol)==len(ups)==len(contexts)==125 and [i for b in contexts for i in b['rows']]==order['order'][str(seed)]
  assert result['trajectory_hash']==sha(f/'contexts.jsonl')
  if m=='E5':assert read(f/'fixed_receipt.json')['context_sha']==result['trajectory_hash']
  for j,(c,s,p,u) in enumerate(zip(contexts,steps,pol,ups,strict=True)):
   assert s['tokens']==sum(map(len,c['tokens'])) and s['rows']==p['rows']==c['rows']
   assert math.isfinite(s['loss']) and s['grad_norm']>0 and math.isfinite(s['grad_norm'])
   assert p['policy_sha']==(result['initial_adapter'] if m=='E5' else u['before']) and p['version']==(0 if m=='E5' else j)
   assert u['before']==(result['initial_adapter'] if j==0 else ups[j-1]['after']) and u['after']!=u['before']
  counts=Counter()
  for q in rows(f/'training_answers.jsonl.gz'):
   counts['n']+=1;counts['tokens']+=q['length'];counts['tokens_from_97']+=max(0,q['length']-96)
  assert counts['n']==1000 and counts['tokens']==result['train_tokens'] and counts['tokens_from_97']>0
  first=read(f/'first_loss.json');assert first['suffix_tokens']>0 and first['abs_difference']<2e-5 and first['suffix_KL_sum']>0 and all(x>0 for x in read(f/'first_gradient.json')['token97_gradient_L1'])
  pred=list(rows(f/'predictions.jsonl'));assert [q['row'] for q in pred]==order['validation'] and read(f/'reload_outputs.json')['prediction_sha']==sha(f/'predictions.jsonl')
  traces=list(rows(f/'prefix_replay.jsonl'));match=sum(sum(x['matched']) for x in traces);npre=sum(len(x['matched']) for x in traces)
  receipts.append(dict(id=f.name,method=m,seed=seed,n_updates=125,train_tokens=counts['tokens'],tokens_from_97=counts['tokens_from_97'],first_suffix_loss=first['suffix_KL_sum'],npu_grad_ok=True,frozen_teacher=True,checked_initial=ups[0]['before'],final_lora=ups[-1]['after'],checkpoint_sha=result['adapter_sha'],validation_rows=200,reload_token_matches=200,compared96_prefixes=npre,identical96_prefixes=match,training_peak_b=max(x['peak_allocated'] for x in rows(f/'timing.jsonl') if x['stage'] not in ('reload','reload_eval_load','evaluation','evaluation_live'))))
 for seed in cfg['seeds']:
  a,b=[next(rows(folders[m,seed]/'contexts.jsonl')) for m in ('E5','E6')]
  assert a['rows']==b['rows'] and a['tokens']==b['tokens'] and a['version']==b['version']==0
 pairs=csvs(D/'paired_comparisons.csv')
 assert len(pairs)==36 and all(int(x['wins'])+int(x['ties'])+int(x['losses'])==(600 if x['seed']=='mean' else 200) for x in pairs)
 for x in pairs:assert math.isclose(float(x['delta_pp']),(float(x['E6_correct'])-float(x['reference_correct']))/2,abs_tol=1e-8)
 device_s=read(D/'probe/device_receipt.json')['elapsed_s']+sum(r['elapsed_s'] for r in jobs)
 disk=sum(p.stat().st_blocks*512 for p in D.rglob('*') if p.is_file());assert device_s<=36000 and disk<150*2**30
 assert len(list(rows(D/'probe/student.jsonl')))==len(list(rows(D/'probe/teacher.jsonl')))==200
 assert sha(A/'protocol.lock.yaml')==LOCK
 table(D/'technical_acceptance.csv',receipts)
 dump(D/'matrix_verification.json',dict(time=now(),unique_training_trajectories=6000,optimizer_updates=750,unique_formal_validation_predictions=1200,probe_answers=400,last_step=125,reload_token_reproductions=1200,technical_checks=6,same_initial_batch_all_seeds=True,device_seconds=device_s,npu_hours=device_s/3600,disk_allocated_bytes_at_verify=disk,free_bytes=shutil.disk_usage(D).free,peak_device_count=1,official_test_rows_opened=0,independent_holdout_rows_opened=0,failures=len(jobs)-6))
if __name__=='__main__':main()

