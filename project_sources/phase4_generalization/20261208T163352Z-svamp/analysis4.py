"""Offline aggregation. One original student per domain; item pairs never cross domains."""
import statistics,json
from collections import defaultdict
import numpy as np
from common4 import *
COLS=('gsm_original','explicit')
DATA=('GSM8K','SVAMP')
NA='NA'
def pct(n,d):return 100*n/d if d else NA
def avg(v):return statistics.mean(v) if v else NA
def sd(v):return statistics.stdev(v) if len(v)>1 else NA
def vectors():
 h=sha(D/'lock.json');assert h==(D/'lock.sha256').read_text().strip()
 lock=read(D/'lock.json');par=read(A/'protocol.lock.yaml')
 assert sha(A/'protocol.lock.yaml')==PARENT and all(sha(D/f)==x for f,x in lock['files'].items())
 idx={r['path']:r['sha256'] for r in csvs(A/'evidence_index.csv')};assert sha(A/'summary.csv')==idx['summary.csv']
 summary={(r['instance'],r['column']):r for r in csvs(A/'summary.csv') if r['source']=='new_validation' and r['instance'] in KEYS and r['column'] in COLS}
 assert len(summary)==20
 groups=defaultdict(dict);sv=D/'svamp_predictions.jsonl.gz'
 for k in KEYS:
  f=A/'rows'/f'{k}.jsonl';assert sha(f)==idx[f'rows/{k}.jsonl']
  rs=rows(f);assert [x['row'] for x in rs]==par['validation_ids']
  groups['GSM8K',k]={x['row']:x for x in rs}
 for x in compressed_rows(sv) if sv.exists() else []:
  k=x['instance'];i=x['id'];g=groups['SVAMP',k];assert k in KEYS and i in lock['sample_ids'] and i not in g and x['lock']==h
  g[i]=x
 return groups,summary,{'GSM8K':par['validation_ids'],'SVAMP':lock['sample_ids']}
def analysis():
 groups,summary,orders=vectors();stats=[];pair=[];lookup={};math_checks={}
 for d in DATA:
  for k in KEYS:
   method,seed=k.split('-');g=groups[d,k];rs=list(g.values());n=len(rs)
   wins=sum(not q['scores'][COLS[0]]['correct'] and q['scores'][COLS[1]]['correct'] for q in rs)
   losses=sum(q['scores'][COLS[0]]['correct'] and not q['scores'][COLS[1]]['correct'] for q in rs)
   for c in COLS:
    n_ok=sum(q['scores'][c]['correct'] for q in rs);n_parsed=sum(q['scores'][c]['value'] is not None for q in rs);cap=sum(q['hit_cap'] for q in rs)
    if d=='GSM8K':
     r=summary[k,c];recorded=tuple(int(r[x]) for x in ('correct','parsed','n','hit_cap_n'))
     assert recorded==(n_ok,n_parsed,n,cap)
     n_ok,n_parsed,n,cap=recorded
    result=dict(dataset=d,method=method,seed=seed,instance=k,row_type='instance',metric=c,seed_n=1 if n else 0,expected_items=200,observed_items=n,status='complete' if n==200 else 'partial' if n else 'missing',correct=n_ok if n else NA,parsed=n_parsed if n else NA,accuracy_pct=pct(n_ok,n),parsed_pct=pct(n_parsed,n),correct_over_parsed=f'{n_ok}/{n_parsed}' if n_parsed else NA,correct_over_parsed_pct=pct(n_ok,n_parsed),hit_cap=cap if n else NA,original_wrong_explicit_right=wins if n else NA,original_right_explicit_wrong=losses if n else NA,accuracy_sample_sd_pp=NA)
    stats.append(result);lookup[d,k,c]=result
  for method in ['E6','E5','E2']:
   for c in COLS:
    allrows=[lookup[d,f'{method}-{s}',c] for s in (42,123,2026)];rr=[r for r in allrows if r['status']=='complete']
    if not rr:continue
    agg=dict(dataset=d,method=method,seed=';'.join(r['seed'] for r in rr),instance=method,row_type='seed_mean',metric=c,seed_n=len(rr),expected_items=200,observed_items=200,status='complete' if len(rr)==3 else 'available_seeds',correct=avg([r['correct'] for r in rr]),parsed=avg([r['parsed'] for r in rr]),accuracy_pct=avg([r['accuracy_pct'] for r in rr]),parsed_pct=avg([r['parsed_pct'] for r in rr]),correct_over_parsed='see instance rows',correct_over_parsed_pct=avg([r['correct_over_parsed_pct'] for r in rr if r['correct_over_parsed_pct']!=NA]),hit_cap=avg([r['hit_cap'] for r in rr]),original_wrong_explicit_right=avg([r['original_wrong_explicit_right'] for r in rr]),original_right_explicit_wrong=avg([r['original_right_explicit_wrong'] for r in rr]),accuracy_sample_sd_pp=sd([r['accuracy_pct'] for r in rr]))
    stats.append(agg)
  for c in COLS:
   for other in ['E0','E5','E2']:
    complete=[];seeds=[]
    def record(delta,seedlist,typ):
     # rows=training seed, cols=common question ID; use all fixed models on every item draw.
     ar=np.array(delta,dtype=float);items=ar.mean(axis=0);n=len(items)
     rng=np.random.default_rng(731908);lower,upper=np.quantile(100*items[rng.integers(n,size=(4000,n))].mean(axis=1),[.025,.975])
     pair.append(dict(dataset=d,metric=c,comparison=f'E6-{other}',row_type=typ,seeds=';'.join(map(str,seedlist)),seed_n=len(seedlist),n_items=n,item_seed_pairs=ar.size,wins=int((ar>0).sum()),losses=int((ar<0).sum()),ties=int((ar==0).sum()),net_correct_questions_per_seed=float(ar.sum(axis=1).mean()),delta_pp=100*ar.mean(),seed_sample_sd_pp=sd(list(100*ar.mean(axis=1))),paired_bootstrap95_lower_pp=lower,paired_bootstrap95_upper_pp=upper,status='complete' if n==200 else 'partial',shared_E0=(other=='E0')))
    for seed in [42,123,2026]:
     x=groups[d,f'E6-{seed}'];y=groups[d,f'{other}-{42 if other=="E0" else seed}']
     ids=[i for i in orders[d] if i in x and i in y]
     if not ids:continue
     delta=[int(x[i]['scores'][c]['correct'])-int(y[i]['scores'][c]['correct']) for i in ids]
     record([delta],[seed],'seed')
     if len(ids)==200:complete.append(delta);seeds.append(seed)
    if complete:record(complete,seeds,'seed_mean')
 for c,expected in [('gsm_original',(0,17/3,17/3)),('explicit',(27,12.5,-14.5))]:
  a=lookup['GSM8K','E0-42',c]['accuracy_pct'];b=next(r['accuracy_pct'] for r in stats if r['dataset']=='GSM8K' and r['method']=='E6' and r['metric']==c and r['row_type']=='seed_mean')
  assert np.allclose((a,b,b-a),expected);math_checks[c]=dict(E0=a,E6=b,delta=b-a)
 table(D/'phase4_results.csv',stats);table(D/'paired_comparisons.csv',pair)
 dump(D/'gsm_reconciliation.json',math_checks)
 return stats,pair,groups
if __name__=='__main__':analysis()

