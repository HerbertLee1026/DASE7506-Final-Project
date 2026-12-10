"""Offline replay on unique validation responses and the saved SVAMP evaluation."""
from paths import *
from training import details,load_docs
import scoring,grading
from opd.data import answer
from decimal import Decimal
from collections import defaultdict
import statistics
import numpy as np
from transformers import AutoTokenizer

def main():
    parent=get(A/'protocol.lock.yaml');phase4=get(F/'lock.json')
    assert sha(A/'protocol.lock.yaml')==phase4['parent_sha']==(A/'protocol.lock.sha256').read_text().strip()
    assert sha(F/'lock.json')==(F/'lock.sha256').read_text().strip()
    with zipfile.ZipFile(ZIP) as z:
        for n in ('grading.py','common4.py','lock.json','svamp_predictions.jsonl.gz','SVAMP.json'):
            assert hashlib.sha256(z.read(n)).hexdigest()==sha(F/n)
    for n in ('scoring.py','sources/gsm_original.py'):assert sha(A/n)==parent['files'][n]
    pold=portable();pfix=portable('fixed'); native_fix=grader_entry('fixed',False)
    fixed=module('sf',D/'fixed/scoring.py');strict=module('hf',D/'fixed/data.py').answer
    fixed.answer=strict
    cfg=get(P/'configs/phase1.json');ids=parent['validation_ids']
    docs=load_docs(cfg['dataset'],ids)
    sv=json.loads((F/'SVAMP.json').read_text(),parse_float=Decimal)
    sv={r['ID']:r for r in sv};archive=F/'svamp_predictions.jsonl.gz'
    tok=AutoTokenizer.from_pretrained(cfg['student'],local_files_only=True,trust_remote_code=False)
    assert sha(archive)==get(F/'verification.json')['prediction_sha256']
    index={r['path']:r['sha256'] for r in csvs(A/'evidence_index.csv')}
    frames=defaultdict(lambda:defaultdict(dict));examples=[];changes=[];tail=[]
    pairs=[];summary=[]
    def append(d,k,i,text,gold,raw_gold,old,new,columns,source,line):
        assert i not in frames[d][k]
        frames[d][k][i]=old,new
        for c in columns:
            o,n=old[c],new[c]
            if (o['value'],o['correct'],o.get('reason'))!=(n['value'],n['correct'],n.get('reason')):
                changes.append(dict(dataset=d,instance=k,id=i,source=str(source.relative_to(P)),line=line,text=text,gold_raw=raw_gold,gold_adapted=gold,metric=c,old=o,new=n))
    for k in parent['models']:
        file=A/'rows'/f'{k}.jsonl';assert sha(file)==index[f'rows/{k}.jsonl']
        for line,q in enumerate(jsrows(file),1):
            i=q['row'];gold=docs[i]['answer'];text=q['raw'];assert q['gold_raw']==gold and q['question']==docs[i]['question'] and q['protocol_sha']==sha(A/'protocol.lock.yaml')
            assert tok.decode(q['token_ids'],skip_special_tokens=True)==text
            old=details(text,gold);new=details(text,gold,fixed,strict)
            deployed=scoring.score(text,gold);revised=fixed.score(text,gold)
            for m in old:
                assert all(old[m][f]==q['scores'][m][f]==deployed[m][f] and new[m][f]==revised[m][f] for f in ('value','correct','span'))
            append('GSM8K',k,i,text,gold,gold,old,new,old.keys(),file,line)
        assert list(frames['GSM8K'][k])==ids
    assert sha(A/'rescores.jsonl')==index['rescores.jsonl']
    seen=set()
    for q in jsrows(A/'rescores.jsonl'):
        k,i=q['instance'],q['row'];old,_=frames['GSM8K'][k][i];assert q['split']=='historical_validation' and (k,i) not in seen
        # Same actual response, including tokens: historical rows are never a second observation.
        seen.add((k,i))
        for c in old:assert all(old[c][f]==q['scores'][c][f] for f in ('value','span','correct'))
    for k in parent['models']:
        cur=list(jsrows(A/'rows'/f'{k}.jsonl'))
        past=parent['models'][k]
        hist=list(jsrows(Path(past['run'])/'predictions.jsonl'))
        assert len(hist)==len(cur)==200
        assert all(a['row']==b['row'] and a['token_ids']==b['token_ids'] and a['raw']==b['raw'] for a,b in zip(cur,hist))
    for line,q in enumerate(jsrows(archive),1):
        k,i=q['instance'],q['id'];text=q['text'];raw=sv[i]['Answer'];gold='#### '+grading.gold_decimal(raw)
        assert q['answer']==grading.gold_decimal(raw) and q['lock']==sha(F/'lock.json') and tok.decode(q['token_ids'],skip_special_tokens=True)==text
        old=details(text,gold);new=details(text,gold,fixed,strict);deployed=grading.evaluate(text,raw)
        assert pold(text,raw)==deployed==q['scores']
        revised=pfix(text,raw);assert revised==native_fix(text,raw)
        for c in ('gsm_original','explicit'):
            for f in ('value','correct'):
                assert old[c][f]==deployed[c][f] and new[c][f]==revised[c][f]
            if c=='explicit':
                for f in ('reason','span','fragment'):assert new[c][f]==revised[c][f]
        append('SVAMP',k,i,text,gold,str(raw),old,new,('gsm_original','explicit'),archive,line)
        if (k,i) in {('E0-42','chal-303'),('E6-42','chal-192'),('E6-123','chal-389')}:
            examples.append(dict(dataset='SVAMP',instance=k,id=i,source_line=line,tail=text[-420:],gold_original=str(raw),gold_adapted=gold,scores=old,corrected=new,portable_original=deployed,portable_corrected=revised))
    assert len(seen)==3400 and len(examples)==3
    baseline3={(r['instance'],r['column']):r for r in csvs(A/'summary.csv') if r['source']=='new_validation'}
    baseline4={(r['dataset'],r['instance'],r['metric']):r for r in csvs(F/'phase4_results.csv') if r['row_type']=='instance'}
    for domain,group in frames.items():
        order=ids if domain=='GSM8K' else phase4['sample_ids']
        cols=['historical','gsm_original','explicit'] if domain=='GSM8K' else ['gsm_original','explicit']
        for k,data in group.items():
            assert list(data)==order
            for c in cols:
                old,new=zip(*data.values())
                a,b=[sum(x[c]['correct'] for x in rr) for rr in (old,new)]
                ap,bp=[sum(x[c]['parsed'] for x in rr) for rr in (old,new)]
                refs=([baseline3[k,c]] if domain=='GSM8K' else [])+([baseline4[domain,k,c]] if (domain,k,c) in baseline4 else [])
                assert refs and all((int(r['correct']),int(r['parsed']))==(a,ap) for r in refs)
                summary.append(dict(dataset=domain,instance=k,metric=c,corrected_column={'gsm_original':'gsm_original','explicit':'explicit_fix1','historical':'historical_exact'}[c],n=len(data),old_correct=a,new_correct=b,delta_correct=b-a,old_parsed=ap,new_parsed=bp,delta_parsed=bp-ap))
        for c in cols:
            for base in ('E0','E2','E5'):
                mats=[[],[]]
                for seed in (42,123,2026):
                    left=group[f'E6-{seed}'];right=group[f'{base}-{42 if base=="E0" else seed}']
                    for v in (0,1):
                        mats[v].append([int(left[i][v][c]['correct'])-int(right[i][v][c]['correct']) for i in order])
                indices=np.random.default_rng(731908).integers(200,size=(4000,200))
                for s in range(4):
                    row=dict(dataset=domain,comparison=f'E6-{base}',metric=c,seed=('42','123','2026','mean')[s],n_items=len(order))
                    for lab,arr in zip(('old','new'),mats):
                        a=np.array(arr) if s==3 else np.array(arr[s:s+1])
                        lo,hi=np.quantile(100*a.mean(axis=0)[indices].mean(axis=1),[.025,.975])
                        row.update({lab+'_'+f:v for f,v in dict(wins=int((a>0).sum()),losses=int((a<0).sum()),ties=int((a==0).sum()),delta_pp=100*a.mean(),lower_pp=lo,upper_pp=hi).items()})
                    row['change_pp']=row['new_delta_pp']-row['old_delta_pp'];pairs.append(row)
    ref={(r['dataset'],r['comparison'],r['metric'],r['seeds'] if r['row_type']=='seed' else 'mean'):r for r in csvs(F/'paired_comparisons.csv')}
    for r in pairs:
        key=tuple(r[x] for x in ['dataset','comparison','metric','seed'])
        if key in ref:
            for a,b in [('wins','wins'),('delta_pp','delta_pp'),('lower_pp','paired_bootstrap95_lower_pp'),('upper_pp','paired_bootstrap95_upper_pp')]: assert np.isclose(r['old_'+a],float(ref[key][b]))
    table('evaluation_counts.csv',summary);table('evaluation_pairs.csv',pairs)
    dump('svamp_examples.json',examples)
    with (D/'fix_differences.jsonl').open('w') as f:
        for r in get(D/'training_fix_differences.json')+changes:lineout(f,r)
    dump('impact_receipt.json',dict(unique_train=3000,unique_validation=len(seen),unique_svamp=sum(map(len,frames['SVAMP'].values())),historical_duplicates_checked=len(seen),paired_reference_rows=len(ref),changed_records=len(changes),train_changes=len(get(D/'training_fix_differences.json')),frozen_primary_sha=sha(A/'protocol.lock.yaml'),phase4_lock=sha(F/'lock.json'),bundle_sha=sha(ZIP)))
if __name__=='__main__':main()

