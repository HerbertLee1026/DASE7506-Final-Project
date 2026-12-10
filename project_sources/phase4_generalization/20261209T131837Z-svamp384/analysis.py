"""CPU reconstruction from committed SVAMP batches and frozen GSM8K validation files."""
from collections import defaultdict
from statistics import mean,stdev
import hashlib,json,math
import numpy as np
from common_ext import *
from grading import evaluate
from data4 import records
from transformers import AutoTokenizer

LABELS={'new':'SVAMP_new','seen':'SVAMP_seen'}
LONG='E6-384'
SHORT='E6-96'
FIXED='E5-384'
BASE='E0-0'
SFT='E2-0'
COMP=[(LONG,k) for k in (BASE,SHORT,FIXED,SFT)]+[(SHORT,BASE)]
NA='NA'
def parse(k):
    m,l,s=k.split('-')
    return m,int(l),int(s)
def kseed(group,s):return f'{group}-{42 if group==BASE else s}'
def pct(a,b):return 100*a/b if b else NA

def gather():
    lk,h=locked();models=read(D/'models.json');data={r['ID']:r for r in records(O/'SVAMP.json')}
    expected={LABELS[sp]:v for sp,v in lk['sample_ids'].items()};expected['GSM8K']=read(A/'protocol.lock.yaml')['validation_ids']
    tokenizer=AutoTokenizer.from_pretrained(models[MODELS[0]]['base'],local_files_only=True)
    eos=lk['generation']['eos_token_id']
    groups=defaultdict(dict);external=[];failures=[]
    def add(q,split):
        ds=LABELS[split];k=q['instance'];i=q['id'];grp=groups[ds,k]
        assert i not in grp and i in expected[ds]
        seq=q['token_ids'];gold=gold_decimal(data[i]['Answer'])
        assert seq and q['n_tokens']==len(seq)<=512 and q['hit_cap']==(len(seq)==512)
        assert q['finish']==('eos' if seq[-1] in eos else 'length') and (seq[-1] in eos or len(seq)==512) and not set(seq[:-1]).intersection(eos)
        assert q['text']==tokenizer.decode(seq,skip_special_tokens=True) and q['answer']==gold
        assert evaluate(q['text'],gold)==q['scores']
        grp[i]=q;external.append(q)
    oldm=read(O/'models.json')
    for r in compressed_rows(O/'svamp_predictions.jsonl.gz'):
        m,s=r['instance'].split('-')
        key=f'{m}-{96 if m in ("E5","E6") else 0}-{s}'
        assert r['lock']==OLD_LOCK
        q={**r,'instance':key,'seed':int(s),'split':'seen','source':'historical_reused','source_instance':r['instance'],'weight_sha':oldm[r['instance']]['sha256'],'audit_lock':h}
        add(q,'seen')
    oldcounts=csvs(O/'phase4_results.csv')
    for r in oldcounts:
        if r['dataset']!='SVAMP' or r['row_type']!='instance':continue
        m=r['method'];k=f'{m}-{96 if m in ("E5","E6") else 0}-{r["seed"]}'; rs=list(groups['SVAMP_seen',k].values()); c=r['metric']
        assert [q['id'] for q in rs]==expected['SVAMP_seen']
        assert sum(q['scores'][c]['correct'] for q in rs)==int(r['correct'])
        assert sum(q['scores'][c]['value'] is not None for q in rs)==int(r['parsed'])
    committed={(r['split'],r['key'],r['offset']):r for r in rows(D/'events.jsonl') if r['event']=='batch'}
    for split,k in lk['task_order']:
        for j in (0,96,192):
            path=task_path(split,k,j)
            if not path.exists():
                failures.append(dict(stage='inference',split=split,instance=k,offset=j,missing_ids=json.dumps(lk['sample_ids'][split][j:j+96]),reason='batch not committed'));continue
            rs=compressed_rows(path)
            assert sha(path)==committed[split,k,j]['batch_file_sha256']
            assert [q['id'] for q in rs]==lk['sample_ids'][split][j:j+96]
            for q in rs:
                assert (q['split'],q['instance'],q['lock'],q['weight_sha'])==(split,k,h,models[k]['sha256'])
                add(q,split)
    histchecks=csvs(V/'model_checks.csv'); prevcounts=csvs(V/'summary.csv')
    for model in histchecks:
        k=model['instance']
        if not (k in MODELS or k.startswith('E5-96-')):continue
        p=Path(model['predictions']);assert sha(p)==model['prediction_sha']
        rs=rows(p);assert [q['row'] for q in rs]==expected['GSM8K']
        for q in rs:
            assert q['protocol_sha']==PARENT
            groups['GSM8K',k][q['row']]=q
        for c in METRICS:
            row=next(r for r in prevcounts if r['instance']==k and r['column']==c)
            assert int(row['correct'])==sum(q['scores'][c]['correct'] for q in rs)
            assert int(row['parsed'])==sum(q['scores'][c]['value'] is not None for q in rs)
    table(D/'failures.csv',failures) if failures else (D/'failures.csv').write_text('stage,split,instance,offset,missing_ids,reason\n')
    dump_compressed(D/'svamp_predictions.jsonl.gz',external)
    assert len({(r['split'],r['instance'],r['id']) for r in external})==len(external)
    assert len(compressed_rows(D/'svamp_predictions.jsonl.gz'))==len(external)
    return groups,expected,external,failures

def analyze(groups,orders):
    results=[];pairs=[];evidence=[]
    for ds,items in orders.items():
        roster=MODELS+([] if ds=='SVAMP_new' else [f'E5-96-{s}' for s in SEEDS])
        for k in roster:
            m,l,s=parse(k);rs=list(groups[ds,k].values());n=len(rs)
            if n==200:assert list(groups[ds,k])==items
            for c in METRICS:
                ok=sum(x['scores'][c]['correct'] for x in rs);parsed=sum(x['scores'][c]['value'] is not None for x in rs)
                wins=sum(not x['scores']['gsm_original']['correct'] and x['scores']['explicit']['correct'] for x in rs)
                losses=sum(x['scores']['gsm_original']['correct'] and not x['scores']['explicit']['correct'] for x in rs)
                results.append(dict(dataset=ds,method=m,training_cap=l or NA,seed=s,instance=k,row_type='instance',metric=c,seed_n=1 if n else 0,expected_items=200,observed_items=n,status='complete' if n==200 else 'partial' if n else 'missing',correct=ok if n else NA,parsed=parsed if n else NA,accuracy_pct=pct(ok,n),parsed_pct=pct(parsed,n),correct_over_parsed=f'{ok}/{parsed}' if parsed else NA,correct_over_parsed_pct=pct(ok,parsed),hit_cap=sum(q['hit_cap'] for q in rs),original_wrong_explicit_right=wins,original_right_explicit_wrong=losses,accuracy_sample_sd_pp=NA))
        for m in sorted({x.rsplit('-',1)[0] for x in roster if not x.startswith('E0')}):
            for c in METRICS:
                rr=[r for r in results if r['dataset']==ds and r['metric']==c and r['instance'].rsplit('-',1)[0]==m and r['row_type']=='instance' and r['status']=='complete']
                if not rr:continue
                row={**rr[0],'row_type':'seed_mean','instance':m,'seed':';'.join(str(r['seed']) for r in rr),'seed_n':len(rr),'accuracy_sample_sd_pp':stdev(r['accuracy_pct'] for r in rr) if len(rr)>1 else NA,'status':'complete' if len(rr)==3 else 'available_seeds','correct_over_parsed':'see instance rows'}
                for f in ('correct','parsed','accuracy_pct','parsed_pct','correct_over_parsed_pct','hit_cap','original_wrong_explicit_right','original_right_explicit_wrong'):
                    nums=[r[f] for r in rr if r[f]!=NA];row[f]=mean(nums) if nums else NA
                results.append(row)
        for left,right in COMP:
            for c in METRICS:
                complete=[]
                def summarize(matrix,seeds,ids,style):
                    x=np.asarray(matrix,dtype=int); d=x.mean(axis=0)
                    boot=np.random.default_rng(731908).integers(len(ids),size=(4000,len(ids)))
                    lo,hi=np.quantile(100*d[boot].mean(axis=1),[.025,.975])
                    pairs.append(dict(dataset=ds,metric=c,comparison=left+' minus '+right,row_type=style,seeds=';'.join(map(str,seeds)),seed_n=len(seeds),n_items=len(ids),item_seed_pairs=x.size,wins=int((x>0).sum()),losses=int((x<0).sum()),ties=int((x==0).sum()),net_correct_questions_per_seed=float(x.sum(axis=1).mean()),delta_pp=100*d.mean(),seed_sample_sd_pp=stdev(100*x.mean(axis=1)) if len(seeds)>1 else NA,paired_bootstrap95_lower_pp=lo,paired_bootstrap95_upper_pp=hi,status='complete' if len(ids)==200 and (style=='seed' or len(seeds)==3) else 'partial',shared_E0=right==BASE))
                for s in SEEDS:
                    a=groups[ds,kseed(left,s)];b=groups[ds,kseed(right,s)]
                    ids=[i for i in items if i in a and i in b]
                    if not ids:continue
                    deltas=[int(a[i]['scores'][c]['correct'])-int(b[i]['scores'][c]['correct']) for i in ids]
                    summarize([deltas],[s],ids,'seed')
                    evidence.append(dict(dataset=ds,comparison=left+' minus '+right,metric=c,seed=s,wins=[i for i,x in zip(ids,deltas) if x>0],losses=[i for i,x in zip(ids,deltas) if x<0]))
                    if ids==items:complete.append((s,deltas))
                if complete:summarize([d for s,d in complete],[s for s,d in complete],items,'seed_mean')
    table(D/'phase4_results.csv',results);table(D/'paired_comparisons.csv',pairs);dump_compressed(D/'paired_question_ids.jsonl.gz',evidence)
    for c,expect in read(D/'historical_reconciliation.json').items():
        row=next(r for r in pairs if r['dataset']=='SVAMP_seen' and r['metric']==c and r['comparison']=='E6-96 minus E0-0' and r['row_type']=='seed_mean')
        assert math.isclose(row['delta_pp'],expect['delta_pp'],abs_tol=1.e-10)
    old=csvs(V/'paired_comparisons.csv')
    for r in pairs:
        if r['dataset']!='GSM8K' or not r['comparison'].startswith('E6-384 minus '):continue
        ref=r['comparison'].split()[-1];ref='E0' if ref==BASE else ref
        if ref==SFT:continue
        s='mean' if r['row_type']=='seed_mean' else r['seeds']
        src=next(z for z in old if z['column']==r['metric'] and z['seed']==s and z['reference']==ref)
        for a,b in [('delta_pp','delta_pp'),('ci_low_pp','paired_bootstrap95_lower_pp'),('ci_high_pp','paired_bootstrap95_upper_pp')]:assert np.isclose(float(src[a]),r[b])
    return results,pairs

if __name__=='__main__':
    groups,orders,external,failures=gather()
    results,pairs=analyze(groups,orders)
    from report_ext import report
    report(groups,orders,external,failures,results,pairs)

