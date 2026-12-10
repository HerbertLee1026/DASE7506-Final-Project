"""No device or scoring-source imports. Rebuild tables from recorded row-level evidence."""
from collections import Counter,defaultdict
from itertools import combinations
from statistics import mean,stdev
import math,datetime
import numpy as np
from io3 import *
COL=('historical','gsm_original','harness_strict','harness_flexible','explicit')
def probabilities(uid,source,key,column,rs):
 n=len(rs);c=sum(x['scores'][column]['correct'] for x in rs);parsed=sum(x['scores'][column]['value'] is not None for x in rs)
 count=lambda fn:sum(fn(x) for x in rs)
 return dict(instance=uid,method=uid.split('-')[0],seed=uid.split('-')[1],source=source,column=column,expected_n=200,n=n,complete=n==200,correct=c,parsed=parsed,correct_pct=100*c/n,parsed_pct=100*parsed/n,correct_of_parsed_pct=100*c/parsed if parsed else "NA",strict_format_n=count(lambda x:x['scores']['historical']['value'] is not None),strict_format_pct=100*count(lambda x:x['scores']['historical']['value'] is not None)/n,hit_cap_n=count(lambda x:x['hit_cap']),hit_cap_pct=100*count(lambda x:x['hit_cap'])/n,length_stop_n=count(lambda x:x['finish_reason']=='length'),eos_n=count(lambda x:x['finish_reason']=='eos'),unknown_stop_n=count(lambda x:x['finish_reason']=='unknown'),semantic_completion='not human adjudicated')
def main():
 hist=rows(D/'rescores.jsonl');split=read(D/'splits.json');val=split['validation'];roster=read(D/'roster.json')
 lock=sha(D/'protocol.lock.yaml');assert lock==(D/'protocol.lock.sha256').read_text().strip()
 old={};new={};stats=[];pair=[];diffs=[];res=[];costs=[]
 rng=np.random.default_rng(731908);indices={}
 def compare(family,k,src,col,first,second,aa,bb,ids):
  a=np.array(aa,dtype=int);b=np.array(bb,dtype=int);diff=b-a;n=len(ids)
  if n not in indices:indices[n]=np.random.default_rng(731908).integers(n,size=(4000,n))
  q=np.quantile(100*diff[indices[n]].mean(axis=1),[.025,.975])
  wins=[i for i,d in zip(ids,diff) if d>0];losses=[i for i,d in zip(ids,diff) if d<0]
  row=dict(family=family,instance=k,source=src,column=col,first=first,second=second,n=n,wins=len(wins),losses=len(losses),ties=n-len(wins)-len(losses),delta_pp=100*diff.mean(),ci95_lower_pp=q[0],ci95_upper_pp=q[1],bootstrap_b=4000,bootstrap_seed=731908)
  pair.append(row);diffs.append(dict(**row,win_ids=wins,loss_ids=losses));return row
 for key,spec in roster.items():
  old[key]=[x for x in hist if x['instance']==key];f=D/'rows'/f'{key}.jsonl'
  new[key]=rows(f) if f.is_file() else []
  assert all(x['protocol_sha']==lock for x in old[key]+new[key])
  for source,batch in [('historical_validation',old[key]),('new_validation',new[key])]:
   if not batch:continue
   ids=[x['row'] for x in batch];assert len(set(ids))==len(ids) and set(ids)<=set(val)
   if len(batch)==200:assert ids==val
   for col in COL:stats.append(probabilities(key,source,key,col,batch))
   for a,b in combinations(COL,2):compare('same_text',key,source,a+'->'+b,a,b,[x['scores'][a]['correct'] for x in batch],[x['scores'][b]['correct'] for x in batch],ids)
  o={r['row']:r for r in old[key]};n={r['row']:r for r in new[key]};common=[i for i in val if i in o and i in n]
  for col in COL:
   if common:compare('same_scorer_regeneration',key,'old_to_new',col,'old','new',[o[i]['scores'][col]['correct'] for i in common],[n[i]['scores'][col]['correct'] for i in common],common)
  for i in common:
   p,q=o[i],n[i];a,b=p['token_ids'],q['token_ids'];diff=next((j for j,(u,v) in enumerate(zip(a,b)) if u!=v),None)
   if diff is None and len(a)!=len(b):diff=min(len(a),len(b))
   res.append(dict(instance=key,row=i,raw_changed=p['raw']!=q['raw'],tokens_changed=a!=b,first_different_new_token_offset=diff,old_token=a[diff] if diff is not None and diff<len(a) else None,new_token=b[diff] if diff is not None and diff<len(b) else None,source=p['source'],source_line=p['source_line'],new_path=str(f),new_line=val.index(i)+1,old_finish=p['finish_reason'],new_finish=q['finish_reason'],flip_by_scorer={k:[p['scores'][k]['correct'],q['scores'][k]['correct']] for k in COL}))
  if new[key]:
   costs.append(dict(instance=key,n=len(new[key]),generate_s=sum(x['amortized_seconds'] for x in new[key]),last_row_written_epoch=f.stat().st_mtime,batches_expected=3,mean_output_tokens=mean(x['length'] for x in new[key])))
 for name,sets in [('historical_validation',old),('new_validation',new)]:
  for seed in ['42','123','2026']:
   for base in ['E2','E5']:
    a0=sets[base+'-'+seed];b0=sets['E6-'+seed]
    a={x['row']:x for x in a0};b={x['row']:x for x in b0};ids=[i for i in val if i in a and i in b]
    if ids:
     for c in COL:compare('paired_methods',seed,name,c,base,'E6',[a[i]['scores'][c]['correct'] for i in ids],[b[i]['scores'][c]['correct'] for i in ids],ids)
 timing=rows(D/'receipts/budget.jsonl');starts=[x for x in timing if x['event']=='start' and x['mode']=='formal']
 prev=read(D/'receipts/filesystem_clock.json')['start_log_file_epoch'] if starts else None
 for c in costs:
  end=c['last_row_written_epoch']
  c['wall_interval_s_measured_to_file_write']=end-prev if prev else None
  c['includes']='storage-clock differences between committed last row writes; first from start receipt mtime; startup, load and I/O included; teardown in process ledger';prev=end
 table(D/'evaluation_cost.csv',costs);table(D/'summary.csv',stats);table(D/'paired_summary.csv',pair)
 grouped=defaultdict(list)
 for x in stats:
  if x['complete']:grouped[x['source'],x['column'],x['method']].append(x)
 agg=[]
 for (src,col,m),xs in grouped.items():
  row=dict(source=src,column=col,method=m,n_seeds=len(xs),n_per_seed=200)
  for attr in ('correct_pct','parsed_pct','correct_of_parsed_pct','strict_format_pct','hit_cap_pct'):
   values=[x[attr] for x in xs if x[attr] not in (None,'NA')]
   row[attr+'_mean']=mean(values) if values else None;row[attr+'_sample_sd']=stdev(values) if len(values)>1 else None;row[attr+'_n']=len(values)
  agg.append(row)
 table(D/'seed_summary.csv',agg)
 for fname,rs in [('paired_ids.jsonl',diffs),('generation_changes.jsonl',res)]:
  with (D/fname).open('w') as f:
   for r in rs:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 out=[]
 for col in COL:
  group=[x for x in pair if x['family']=='same_text' and x['source']=='historical_validation' and x['first']=='historical' and x['second']==col]
  out.append(dict(method=col,correct=sum(x['correct'] for x in stats if x['source']=='historical_validation' and x['column']==col),parsed=sum(x['parsed'] for x in stats if x['source']=='historical_validation' and x['column']==col),n=len(hist),wins=sum(x['wins'] for x in group),losses=sum(x['losses'] for x in group),unique_question_ids_flipped=len({i for x in diffs if x['family']=='same_text' and x['source']=='historical_validation' and x['first']=='historical' and x['second']==col for i in x['win_ids']+x['loss_ids']})))
 table(D/'same_text_totals.csv',out)
 dump(D/'receipts/analysis_counts.json',dict(history=len(hist),new=sum(map(len,new.values())),paired=len(res),changed_text=sum(x['raw_changed'] for x in res),changed_tokens=sum(x['tokens_changed'] for x in res),missing={k:[i for i in val if i not in {x['row'] for x in new[k]}] for k in roster if len(new[k])!=200}))
if __name__=='__main__':main()
