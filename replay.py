"""Rebuild all primary statistics from archived completions. Python 3.11+, NumPy."""
import argparse,csv,gzip,json,statistics,sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scorers'))
from gsm_original_core import extract_answer,is_correct,INVALID_ANS
from scoring import explicit,numeric

METRICS=('gsm_original','explicit')
SEEDS=(42,123,2026)
COMPARISONS=(('E6-384','E0-0'),('E6-384','E6-96'),('E6-384','E5-384'),('E6-384','E2-0'),('E6-96','E0-0'))
STATES={'GSM8K_dev':'development_validation','SVAMP_seen':'seen_descriptive','SVAMP_new':'preregistered_new_sample','GSM8K_holdout':'sealed_not_run'}
P3=ROOT/'project_sources/phase3ab_length384/20261209T125827Z-gsm8k'
P4=ROOT/'project_sources/phase4_generalization/20261209T131837Z-svamp384'
NA='NA'
def load(p):
    return json.loads(p.read_bytes())
def csvs(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,records):
    with p.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
def jsonlines(p):
    with gzip.open(p,'rt',encoding='utf8') as f:
        for line in f:yield json.loads(line)
def canonical(x):
    assert isinstance(x,Decimal) and x.is_finite()
    if not x:return '0'
    s=format(x,'f')
    return s.rstrip('0').rstrip('.') if '.' in s else s
def collect():
    orders=load(ROOT/'inputs/order.json')
    assert all(len(v)==len(set(v))==200 for v in orders.values())
    assert set(orders['SVAMP_new']).isdisjoint(orders['SVAMP_seen'])
    data=json.loads((ROOT/'inputs/SVAMP.json').read_bytes(),parse_float=Decimal,parse_int=Decimal)
    svamp={r['ID']:canonical(r['Answer']) for r in data}
    values=defaultdict(dict)
    for filename in ('gsm8k_dev.jsonl.gz','svamp.jsonl.gz'):
        for r in jsonlines(ROOT/'predictions'/filename):
            if 'gold_raw' in r:dataset='GSM8K_dev';gold=r['gold_raw']
            else:
                dataset={'seen':'SVAMP_seen','new':'SVAMP_new'}[r['split']]
                assert r['answer']==svamp[r['id']];gold='#### '+r['answer']
            key=dataset,r['instance'];qid=r['id'];text=r['text']
            assert qid not in values[key] and qid in orders[dataset]
            raw=extract_answer(text);value=None if raw==INVALID_ANS else raw
            end=explicit(text)['value']
            obtained={'gsm_original':(value,is_correct(text,{'answer':gold})),
                      'explicit':(end,end is not None and end==numeric(extract_answer(gold)))}
            for metric,(v,ok) in obtained.items():
                expected=r['scores'][metric]
                assert (v,ok)==(expected['value'],expected['correct']),(key,qid,metric)
            values[key][qid]=obtained
    assert len(values)==52 and sum(len(x) for x in values.values())==10400
    assert all(list(r)==orders[ds] for (ds,_),r in values.items())
    return orders,values
def summarize(orders,values):
    scores=[];pairs=[]
    def score_row(ds,k,col,n,c,p,status):
        method,length,seed=k.split('-')
        return dict(dataset=ds,evidence=STATES[ds],instance=k,model=method,training_cap=length if length!='0' else NA,seed=seed,scorer=col,expected_questions=500 if ds=='GSM8K_holdout' else 200,observed_questions=n,correct=c,parsed=p,accuracy_pct=100*c/n if n else NA,correct_pct_of_parsed=100*c/p if n and p else NA,status=status)
    for (ds,k),responses in sorted(values.items()):
        for col in METRICS:
            scores.append(score_row(ds,k,col,len(responses),sum(r[col][1] for r in responses.values()),sum(r[col][0] is not None for r in responses.values()),'complete'))
    for key in ['E0-0-42']+[f'{m}-{s}' for s in SEEDS for m in ('E6-384','E6-96','E5-384')]:
        for c in METRICS:scores.append(score_row('GSM8K_holdout',key,c,0,NA,NA,'not_evaluated'))
    bootstrap=np.random.default_rng(731908).integers(200,size=(4000,200))
    for ds in STATES:
        n=500 if ds=='GSM8K_holdout' else 200
        comps=COMPARISONS[:3] if ds=='GSM8K_holdout' else COMPARISONS
        for left,right in comps:
            for c in METRICS:
                stack=[]
                for seed in (*SEEDS,'mean'):
                    record=dict(dataset=ds,evidence=STATES[ds],left=left,right=right,seed=seed,scorer=c,expected_questions=n,observed_questions=0 if ds=='GSM8K_holdout' else n,number_seeds=(3 if seed=='mean' else 1) if ds!='GSM8K_holdout' else 0,left_correct=NA,right_correct=NA,denominator_per_seed=NA,net_correct_per_seed=NA,delta_pp=NA,ci_low_pp=NA,ci_high_pp=NA,seed_sd_pp=NA,left_only=NA,right_only=NA,tied=NA,item_seed_pairs=NA,status='not_evaluated' if ds=='GSM8K_holdout' else 'complete')
                    if ds!='GSM8K_holdout':
                        if seed!='mean':
                            ar=[]
                            for method in (left,right):
                                k=method+'-'+str(42 if method=='E0-0' else seed)
                                ar.append([int(values[ds,k][i][c][1]) for i in orders[ds]])
                            stack.append(ar)
                        arr=np.array(stack if seed=='mean' else [stack[-1]],dtype=int)
                        gains=arr[:,0]-arr[:,1];d=gains.mean(axis=0)
                        ci=np.quantile(100*d[bootstrap].mean(axis=1),[.025,.975])
                        norm=(lambda v:float(v)) if seed=='mean' else (lambda v:int(v))
                        record.update(left_correct=norm(arr[:,0].sum(axis=1).mean()),right_correct=norm(arr[:,1].sum(axis=1).mean()),denominator_per_seed=n,net_correct_per_seed=norm(gains.sum(axis=1).mean()),delta_pp=100*d.mean(),ci_low_pp=ci[0],ci_high_pp=ci[1],seed_sd_pp=statistics.stdev(100*gains.mean(axis=1)) if seed=='mean' else NA,left_only=int((gains>0).sum()),right_only=int((gains<0).sum()),tied=int((gains==0).sum()),item_seed_pairs=gains.size)
                    pairs.append(record)
    return scores,pairs
def verify(scores,pairs):
    phase3={(r['instance'],r['column']):r for r in csvs(P3/'summary.csv')}
    phase4={(r['dataset'],r['instance'],r['metric']):r for r in csvs(P4/'phase4_results.csv') if r['row_type']=='instance'}
    old2={ (r['instance'],r['metric']):r for r in csvs(ROOT/'project_sources/phase2_length384/20261209T091620Z-gsm8k/method_comparison.csv') if r['row_type']=='seed'}
    n3=n4=n2=0
    for r in scores:
        ds=r['dataset'];k=r['instance'];m=r['scorer']
        if ds=='GSM8K_holdout':continue
        if ds=='GSM8K_dev':
            q=old2[k,m];assert (r['correct'],r['parsed'])==(int(q['correct']),int(q['extracted']))
            n2+=1
            if (k,m) in phase3:
                q=phase3[k,m];assert (r['correct'],r['parsed'])==(int(q['correct']),int(q['parsed']));n3+=1
        key=('GSM8K' if ds=='GSM8K_dev' else ds,k,m)
        if key in phase4:
            q=phase4[key];assert (r['correct'],r['parsed'],r['observed_questions'])==tuple(int(q[f]) for f in ('correct','parsed','observed_items'));n4+=1
    archive={(r['dataset'],r['comparison'],r['metric'],r['seeds'],r['row_type']):r for r in csvs(P4/'paired_comparisons.csv')}
    n_pairs=0
    for r in pairs:
        if r['status']!='complete':continue
        meanrow=r['seed']=='mean'
        key=('GSM8K' if r['dataset']=='GSM8K_dev' else r['dataset'],r['left']+' minus '+r['right'],r['scorer'],'42;123;2026' if meanrow else str(r['seed']),'seed_mean' if meanrow else 'seed')
        q=archive[key]
        for f,old in [('net_correct_per_seed','net_correct_questions_per_seed'),('delta_pp','delta_pp'),('ci_low_pp','paired_bootstrap95_lower_pp'),('ci_high_pp','paired_bootstrap95_upper_pp'),('left_only','wins'),('right_only','losses'),('tied','ties')]:
            assert np.isclose(float(q[old]),float(r[f]),atol=1e-10,rtol=0),(key,old)
        n_pairs+=1
    assert (n2,n3,n4,n_pairs)==(46,34,90,120)
    return dict(unique_answers=10400,gsm8k_dev=4600,svamp_seen=3200,svamp_new=2600,recomputed_answer_scorer_decisions=20800,saved_decision_or_extraction_mismatches=0,p2_metric_rows_checked=n2,p3_metric_rows_checked=n3,p4_metric_rows_checked=n4,paired_rows_checked=n_pairs,paired_interval_mismatches=0,holdout_observed=0,official_test_predictions_read=0)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=ROOT/'recomputed')
    args=ap.parse_args()
    orders,values=collect();scores,pairs=summarize(orders,values);check=verify(scores,pairs)
    out=args.out;out.mkdir(exist_ok=True,parents=True)
    write(out/'absolute_scores.csv',scores);write(out/'main_table.csv',pairs)
    (out/'replay_receipt.json').write_text(json.dumps(check,indent=2)+'\n')
    print(json.dumps(check,ensure_ascii=False))
if __name__=='__main__':main()

