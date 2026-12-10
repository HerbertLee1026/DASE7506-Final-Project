"""Rebuild counts and paired effects from saved trajectories and validation outputs."""
from shared import *
import argparse,statistics,gc
from collections import Counter
import numpy as np
from transformers import AutoTokenizer

def inspect_contexts(f,method,seed,limit,order,sel,tok,save):
 ctx=f/'contexts.jsonl';result=read(f/'result.json')
 if method=='E4':ctx=H/'runs'/result['source_id']/'contexts.jsonl'
 assert sha(ctx)==result['trajectory_hash']
 if save:
  policy=list(rows(f/'generation_policies.jsonl')); updates=list(rows(f/'policy_updates.jsonl'))
  assert len(updates)==len(policy)==125
  assert all(x['before']!=x['after'] for x in updates)
  assert all(a['after']==b['before'] for a,b in zip(updates,updates[1:]))
  if method=='E5':assert read(f/'fixed_receipt.json')['context_sha']==sha(ctx)
 dest=gzip.open(f/'training_answers.jsonl.gz','wt',encoding='utf-8') if save else None
 count=Counter();visit=[]
 try:
  for j,(b,st) in enumerate(zip(rows(ctx),rows(f/'steps.jsonl'),strict=True)):
   assert b['rows']==st['rows']==order[j*8:j*8+8] and st['lengths']==list(map(len,b['tokens']))
   if save:
    assert b['version']==policy[j]['version']==(0 if method=='E5' else j)
    assert policy[j]['policy_sha']==(updates[0]['before'] if method=='E5' else updates[j]['before'])
   for i,seq in zip(b['rows'],b['tokens'],strict=True):
    visit.append(i);n=len(seq);raw=tok.decode(seq,skip_special_tokens=True);gold=sel[i]['answer'];sc=marks(raw,gold)
    count.update(dict(n=1,tokens=n,hit=n==limit,eos=seq[-1] in [151643,151645]))
    for c in COL:
     count[c+'_parsed']+=sc[c]['value'] is not None;count[c+'_correct']+=sc[c]['correct']
    if dest:dest.write(json.dumps(dict(instance=f.name,seed=seed,row=i,step=j+1,version=b['version'],token_ids=seq,length=n,hit_cap=n==limit,raw=raw,gold_raw=gold,scores=sc),ensure_ascii=False,separators=(',',':'))+'\n')
 finally:
  if dest:dest.close()
 assert visit==order and count['tokens']==result['train_tokens']
 return count

def main(partial=False):
 cfg=read(D/'config.json');c=cfg['base_config'];sp=read(D/'split.json');hist=read(D/'historical_models.json')
 sel=docs(c['dataset'],sp['train']+sp['validation']);tok=AutoTokenizer.from_pretrained(c['student'],local_files_only=True)
 res=[];inv=[];weights=[];cases={};foot={};stage_timings=[]
 oldcats=csvs(H/'all_experiments.csv');catalog={r['id']:r for r in oldcats}
 idx={r['path']:r['sha256'] for r in csvs(A/'evidence_index.csv')}
 oldsummary={(r['instance'],r['column']):r for r in csvs(D/'historic_validation.csv')}
 def add(method,seed,limit,folder,pred_path,npu,source,weight,wsha):
  key=f'{method}-{limit}-{seed}';new=source=='new'; preds=list(rows(pred_path));assert [q['row'] for q in preds]==sp['validation']
  if new:
   assert sha(pred_path)==read(folder/'reload_outputs.json')['prediction_sha']
   assert read(folder/'reload_outputs.json')['verified_token_identical']==200
  else:assert sha(pred_path)==idx['rows/'+pred_path.name]
  for q in preds:
   i=q['row'];assert q['raw']==tok.decode(q['token_ids'],skip_special_tokens=True) and q['gold_raw']==sel[i]['answer'] and q['length']==len(q['token_ids'])<=512
   scores=marks(q['raw'],q['gold_raw'])
   assert all(q['scores'][col]['correct']==scores[col]['correct'] and q['scores'][col]['value']==scores[col]['value'] for col in COL)
  cases[key]=preds; train=method not in ('E0','E1')
  trainr=read(folder/'result.json');training_s=trainr['physical_train_s'] if train else 0.;tokens=trainr['train_tokens'] if train else 0
  peak=trainr['peak_train_b']/2**30 if train else 0
  if new:
   times=list(rows(folder/'timing.jsonl'));train_times=[r for r in times if r['stage'] not in ('reload','reload_eval_load','evaluation','evaluation_live')]
   peak=max(r['peak_allocated'] for r in train_times)/2**30
   for n in sorted({r['stage'] for r in times}):
    rr=[r for r in times if r['stage']==n];stage_timings.append(dict(id=folder.name,method=method,seed=seed,stage=n,count=len(rr),total_s=sum(r['seconds'] for r in rr),peak_allocated_gib=max(r['peak_allocated'] for r in rr)/2**30))
  cr=inspect_contexts(folder,method,seed,limit,sp['order'][str(seed)],sel,tok,new) if method in ('E3','E4','E5','E6') else None
  weights.append(dict(instance=key,experiment=folder.name,path=str(weight),sha256=wsha,source=source,protocol_sha=LOCK,predictions=str(pred_path),prediction_sha=sha(pred_path)))
  for col in COL:
   ns=sum(q['scores'][col]['correct'] for q in preds);np_=sum(q['scores'][col]['value'] is not None for q in preds)
   if not new:
    h=oldsummary[f'{method}-{seed}',col];assert (ns,np_)==(int(h['correct']),int(h['parsed']))
   res.append(dict(row_type='seed',split='validation',method=method,seed=seed,training_generation_limit=limit if method not in ('E0','E1','E2') else 'NA',instance=key,source=source,metric=col,n_seeds=1,n_items=200,correct=ns,accuracy_pct=ns/2,extracted=np_,extraction_pct=np_/2,val_hit_cap=sum(q['hit_cap'] for q in preds),val_hit_cap_pct=sum(q['hit_cap'] for q in preds)/2,train_tokens=tokens,physical_train_h=training_s/3600,run_device_h=npu/3600,train_peak_gib=peak,train_rollouts=cr['n'] if cr else 'NA',train_hit_cap=cr['hit'] if cr else 'NA',train_cap_pct=cr['hit']/10 if cr else 'NA',train_parsed=cr[col+'_parsed'] if cr else 'NA',train_parse_pct=cr[col+'_parsed']/10 if cr else 'NA',train_correct=cr[col+'_correct'] if cr else 'NA',experiment_id=folder.name))
  if not new:
   src=catalog[folder.name];inv.append(dict(**src,source='historical_reused',limit=limit,validation_prediction_source=str(pred_path)))
 for k,spec in hist.items():
  m,s=k.split('-');f=Path(spec['run']);meta=read(f/'meta.json')
  add(m,int(s),96 if m not in ['E0','E1','E2'] else 0,f,Path(spec['predictions']),meta['elapsed'],'historical',spec['weight'],spec['sha256'])
 jobs=list(rows(D/'jobs.jsonl')) if (D/'jobs.jsonl').exists() else []
 for r in jobs:
  f=Path(r['path']);m=r['method'];s=r['seed'];eff=read(f/'effective.json')
  inv.append(dict(phase='2-length384',id=f.name,status=r['status'],stage='train',method=m,seed=s,start=eff['start'],end=r['end'],hours=r['elapsed_s']/3600,git=eff['git'],command=' '.join(eff['command']),path=str(f),error=None if r['status']=='passed' else 'see console.log',source='new',limit=384))
  if r['status']=='passed':
   tr=read(f/'result.json');q=list(rows(f/'predictions.jsonl'))
   inv[-1].update(correct=tr['validation']['correct'],questions=len(q),extracted=tr['validation']['parsed'],tokens=tr['train_tokens'],updates=tr['steps'],checkpoint=tr['checkpoint'],validation_gsm_correct=sum(x['scores']['gsm_original']['correct'] for x in q),validation_explicit_correct=sum(x['scores']['explicit']['correct'] for x in q))
   add(m,s,384,f,f/'predictions.jsonl',r['elapsed_s'],'new',f/tr['checkpoint'],tr['adapter_sha'])
 for s in cfg['seeds']:
  for m in cfg['methods_to_train']:
   if not any(r['method']==m and r['seed']==s and r['status']=='passed' for r in jobs):
    inv.append(dict(phase='2-length384',id=f'{m}-384-{s}',status='pending_or_incomplete',stage='train',method=m,seed=s,source='new',limit=384))
 probe_done=(D/'probe/device_receipt.json').is_file()
 inv.append(dict(phase='2-length384',id='probe',status='passed' if probe_done else 'running',stage='paired_prefix_probe',method='E0/E1',seed=42,source='new',path=str(D/'probe'),hours=read(D/'probe/device_receipt.json')['elapsed_s']/3600 if probe_done else None,limit=384))
 table(D/'all_experiments.csv',inv);table(D/'weights.csv',weights)
 if stage_timings:table(D/'stage_timing_summary.csv',stage_timings)
 paired=[];rng=np.random.default_rng(731908);boot=rng.integers(200,size=(4000,200))
 for other in ('E0','E6-96','E5-384'):
  for col in COL:
   all_delta=[];ss=[]
   for seed in cfg['seeds']:
    key=f'E6-384-{seed}';base='E0-0-42' if other=='E0' else f'{other}-{seed}'
    if key not in cases or base not in cases:continue
    a,b=cases[key],cases[base];assert [q['row'] for q in a]==[q['row'] for q in b]==sp['validation']
    x=np.array([int(q['scores'][col]['correct']) for q in a]);y=np.array([int(q['scores'][col]['correct']) for q in b]);delta=x-y
    lo,hi=np.quantile(100*delta[boot].mean(axis=1),[.025,.975]);all_delta.append(delta);ss.append(seed)
    paired.append(dict(comparison='E6-384 minus '+other,seed=seed,metric=col,n=200,E6_correct=int(x.sum()),reference_correct=int(y.sum()),net_correct=int(delta.sum()),wins=int((delta>0).sum()),losses=int((delta<0).sum()),ties=int((delta==0).sum()),delta_pp=100*delta.mean(),ci_low_pp=lo,ci_high_pp=hi,win_ids=json.dumps([q['row'] for q,d in zip(a,delta) if d>0]),loss_ids=json.dumps([q['row'] for q,d in zip(a,delta) if d<0])))
   if len(ss)==3:
    ar=np.array(all_delta);mean=ar.mean(axis=0);lo,hi=np.quantile(100*mean[boot].mean(axis=1),[.025,.975])
    rr=paired[-3:];paired.append(dict(comparison='E6-384 minus '+other,seed='mean',metric=col,n=200,E6_correct=statistics.mean(r['E6_correct'] for r in rr),reference_correct=statistics.mean(r['reference_correct'] for r in rr),net_correct=ar.sum(axis=1).mean(),wins=int((ar>0).sum()),losses=int((ar<0).sum()),ties=int((ar==0).sum()),delta_pp=100*mean.mean(),seed_sd_pp=statistics.stdev(100*ar.mean(axis=1)),ci_low_pp=lo,ci_high_pp=hi))
 if paired:table(D/'paired_comparisons.csv',paired)
 agg=[]
 for m in ['E2','E3','E4','E5','E6']:
  for src in ['new','historical']:
   for col in COL:
    ss=[r for r in res if r['method']==m and r['source']==src and r['metric']==col]
    if len(ss)==3:
     meanrow=dict(row_type='aggregate',method=m,source=src,seed='mean',metric=col,n_seeds=3,n_items=200,training_generation_limit=ss[0]['training_generation_limit'],split='validation')
     for field in ['correct','accuracy_pct','extraction_pct','val_hit_cap_pct','train_tokens','physical_train_h','run_device_h','train_peak_gib','train_cap_pct','train_parse_pct']:
      vals=[r[field] for r in ss if r[field]!='NA']
      if vals:meanrow[field]=statistics.mean(vals);meanrow[field+'_sd']=statistics.stdev(vals)
     agg.append(meanrow)
 table(D/'method_comparison.csv',res+agg)
 if not partial:assert sum(r['status']=='passed' for r in jobs)==6 and len(paired)==36
 dump(D/'analysis_receipt.json',dict(new_instances=sum(r['status']=='passed' for r in jobs),historical_instances=17,technical_checks=True,at=now(),deduplicated_validation_rows=sum(map(len,cases.values())),no_test=True))
if __name__=='__main__':main('--partial' in __import__('sys').argv)

