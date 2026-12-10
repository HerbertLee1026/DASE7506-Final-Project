"""Recover exactly one copy of each formal online student training trajectory."""
import random, statistics, json, io
from collections import Counter
from transformers import AutoTokenizer
from dulwich.repo import Repo
from dulwich.object_store import tree_lookup_path
from paths import *
from opd.data import answer, through_eos, prompt_ids
import scoring as sc
SEEDS=(42,123,2026)
FILE_LOG=[]
def track(p,role):
    FILE_LOG.append(dict(role=role,path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
def git_source(repo,rev,path,local):
    repo=Repo(str(repo));commit=repo[rev.encode()]
    _,obj=tree_lookup_path(repo.__getitem__,commit.tree,path.encode())
    raw=repo[obj].data
    return dict(commit=rev,path=path,blob=obj.decode(),sha256=hashlib.sha256(raw).hexdigest(),matches_current=raw==local.read_bytes())
def details(text,gold,scorer=sc,strict=answer):
    h=strict(text);g=sc._gsm.extract_answer(text);e=scorer.explicit(text)
    gold_h=strict(gold);gold_g=sc._gsm.extract_answer(gold);gold_e=sc.numeric(gold_g)
    assert gold_h is not None and gold_g!=sc._gsm.INVALID_ANS and gold_e is not None
    hm=sc.STRICT.search(text) if h is not None else None;gm=sc.MARK.search(text)
    def entry(m,val,ref):
        return dict(fragment=m[0].strip() if m else None,extracted=m[1] if m else None,span=list(m.span(1)) if m else None,value=val,reference=ref,parsed=val is not None,correct=val is not None and val==ref)
    return dict(historical=entry(hm,h,gold_h),gsm_original=entry(gm,g if g!=sc._gsm.INVALID_ANS else None,gold_g),
                explicit=dict(fragment=e['fragment'],extracted=e['fragment'],span=e['span'],value=e['value'],reference=gold_e,parsed=e['value'] is not None,correct=e['value'] is not None and e['value']==gold_e,reason=e['reason']))
def load_docs(dataset,ids):
    import pyarrow as pa
    root=Path(dataset)/'train'
    tables=[]
    for part in get(root/'state.json')['_data_files']:
        with pa.memory_map(str(root/part['filename']),'r') as stream:
            tables.append(pa.ipc.open_stream(stream).read_all())
    return dict(zip(ids,pa.concat_tables(tables).take(ids).to_pylist(),strict=True))
def freeze_versions(metas):
    src=[]
    for m in metas:
        for key,root,paths in [('git',H,['engine.py','common.py']),('phase1_git',P,['opd/model.py','opd/data.py'])]:
            for path in paths:
                x=git_source(root,m[key],path,root/path)
                if not x['matches_current']:
                    import ast
                    repo=Repo(str(root));old=repo[x['blob'].encode()].data
                    def functions(raw):
                        return {n.name:ast.dump(n) for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef)}
                    previous=functions(old);current=functions((root/path).read_bytes())
                    changed=[n for n in sorted(previous.keys() | current.keys()) if previous.get(n)!=current.get(n)]
                    x['changed_functions']=changed
                    assert path=='common.py' and not set(changed)&{'split','order','required'}
                src.append(dict(run=m['id'],**x))
    head=Repo(str(H)).head().decode()
    for path in ['analysis.py','report.py','phase2_report.md','products/rollout_summary.csv','finish.py']:
        try:x=git_source(H,head,path,H/path)
        except KeyError:continue
        assert x['matches_current'];src.append(dict(run='final_snapshot',**x))
    dump('source_versions.json',src)
def main():
    cfg=get(P/'configs/phase1.json');assets=P/'runs/20261205T134546Z-assets-26125202'
    split=get(assets/'split.json');base=split['train_ids'][:1000];val=split['validation_ids']+split['train_ids'][1000:1168]
    docs=load_docs(cfg['dataset'],base);tok=AutoTokenizer.from_pretrained(cfg['student'],local_files_only=True,trust_remote_code=False)
    eos=get(Path(cfg['student'])/'generation_config.json')['eos_token_id']
    assert set(eos)=={151645,151643} and tok.pad_token_id==151643 and not set(base).intersection(val)
    raw_summary={int(r['seed']):r for r in csvs(H/'products/rollout_summary.csv') if r['method']=='E6'}
    selected=[r for r in csvs(H/'all_experiments.csv') if (r['phase'],r['stage'],r['method'],r['status'])==('2','train','E6','passed')]
    sources=[(r['model_run'],int(r['seed'])) for r in csvs(H/'method_comparison.csv') if (r['row_type'],r['split'],r['method'])==('seed','validation','E6')]
    assert sorted(sources)==sorted((r['id'],int(r['seed'])) for r in selected)
    assert len({r['source'] for r in raw_summary.values()})==3
    assert sorted(int(r['seed']) for r in selected)==sorted(SEEDS) and len(selected)==3
    fixed=module('strict_exact_train',D/'fixed/data.py').answer;fix_sc=module('fixed_sc_train',D/'fixed/scoring.py')
    strata=[];counts=[];metas=[];repairs=[];allkeys=set()
    for p in [assets/'split.json',P/'configs/phase1.json',H/'all_experiments.csv',H/'products/rollout_summary.csv',H/'phase2_report.md',H/'analysis.py',H/'report.py',H/'logs/final-report-build.log',H/'phase2_experiment_plan.yaml',H/'engine.py',P/'opd/data.py',P/'opd/model.py',A/'protocol.lock.yaml',F/'lock.json',ZIP,Path(cfg['dataset'])/'train/state.json',*Path(cfg['dataset']).glob('train/*.arrow'),*[Path(cfg['student'])/n for n in ('tokenizer.json','tokenizer_config.json','generation_config.json','merges.txt','vocab.json')]]:
        track(p,'input')
    with gzip.GzipFile(str(D/'training_rows.jsonl.gz'),'wb',mtime=0) as gz, io.TextIOWrapper(gz,encoding='utf-8') as output,(D/'training_disagreements.jsonl').open('w') as dif:
        for record in selected:
            folder=P/record['path'];seed=int(record['seed']);rid=record['id']
            m=get(folder/'meta.json');metas.append(m);result=get(folder/'result.json')
            for n in ('meta.json','result.json','steps.jsonl','contexts.jsonl'):track(folder/n,'E6 '+str(seed))
            assert m['method']=='E6' and m['stage']=='train' and m['seed']==seed and m['id']==rid==folder.name and m['git']==record['git'] and record['checkpoint']=='checkpoint-125'
            target=base.copy();random.Random(seed).shuffle(target);assert target==m['inputs']['train'] and m['inputs']['evaluate']==val
            archive=folder/'contexts.jsonl';stepfile=folder/'steps.jsonl';assert sha(archive)==result['trajectory_hash']==raw_summary[seed]['context_sha']
            seen=[];cells=Counter();count=Counter();tokens=0
            for line,(b,s) in enumerate(zip(jsrows(archive),jsrows(stepfile),strict=True),1):
                assert b['step']==s['step']==line and b['rows']==s['rows'] and b['version']==s['policy_version']==line-1
                assert [len(x) for x in b['tokens']]==s['lengths'] and sum(s['lengths'])==s['tokens']
                prompts=[prompt_ids(tok,cfg['prompt'],docs[i]['question']) for i in b['rows']]
                assert sum(map(len,prompts))==s['prompt_tokens'] and s['allocated_tokens']==s['prompt_tokens']+s['tokens']
                texts=tok.batch_decode(b['tokens'],skip_special_tokens=True);tokens+=s['tokens']
                for slot,(qid,seq,text) in enumerate(zip(b['rows'],b['tokens'],texts,strict=True),1):
                    seen.append(qid);uid=f'{rid}/step-{line}/row-{qid}'
                    assert uid not in allkeys;allkeys.add(uid);assert through_eos(seq,eos)==seq and len(seq)<=96 and seq
                    loc=[j for j,t in enumerate(seq,1) if t in eos];assert not loc or loc==[len(seq)]
                    cap=len(seq)==96;end=bool(loc);reason='length_only' if cap and not end else 'eos_at_limit' if cap and end else 'eos_before_limit' if end else 'unknown'
                    # No per-sample HF finish_reason was stored in training contexts.
                    assert tok.decode(seq,skip_special_tokens=True)==text
                    gold=docs[qid]['answer'];scr=details(text,gold);h,e=scr['historical'],scr['explicit']
                    tag='both' if h['parsed'] and e['parsed'] else 'strict_only' if h['parsed'] else 'explicit_only' if e['parsed'] else 'neither'
                    pair=(cap,tag);cells[pair,'n']+=1;cells[pair,'strict_correct']+=h['correct'];cells[pair,'explicit_correct']+=e['correct']
                    count.update(dict(raw_rows=1,hit_96=cap,length_only=(reason=='length_only'),eos_at_96=(reason=='eos_at_limit'),eos_before_96=(reason=='eos_before_limit'),unknown_by_evidence=(reason=='unknown'),strict_parsed=h['parsed'],strict_correct=h['correct'],hit_and_parsed=cap and h['parsed'],explicit_parsed=e['parsed'],explicit_correct=e['correct'],pad_id_final=seq[-1]==tok.pad_token_id))
                    r=dict(seed=seed,run_id=rid,trajectory_id=uid,gsm_train_row=qid,step=line,slot_1based=slot,policy_version=b['version'],source=str(archive.relative_to(P)),line_1based=line,step_source=str(stepfile.relative_to(P)),token_ids=seq,new_tokens=len(seq),hit_96=cap,eos_position_1based=loc[0] if loc else None,eos_id=seq[-1] if end else None,actual_stop_reason='unknown',derived_stop=reason,text=text,gold_raw=gold,scores=scr,parse_stratum=tag)
                    lineout(output,r)
                    if h['parsed']!=e['parsed'] or h['correct']!=e['correct'] or (h['parsed'] and e['parsed'] and Decimal(h['value'])!=Fraction(e['value'])):
                        lineout(dif,r)
                    fs=details(text,gold,fix_sc,fixed)
                    for metric in ['historical','explicit']:
                        old,new=scr[metric],fs[metric]
                        if (old['value'],old['correct'],old.get('reason'))!=(new['value'],new['correct'],new.get('reason')):
                            repairs.append(dict(dataset='E6_train',instance=rid,id=uid,text=text,gold_raw=gold,metric=metric,old=old,new=new))
            assert seen==target and len(set(seen))==1000 and line==125 and tokens==result['rollout_tokens']
            for a,b in [('n','raw_rows'),('parsed','strict_parsed'),('hit_cap','hit_96')]:
                assert int(raw_summary[seed][a])==count[b]
            assert raw_summary[seed]['source']==rid
            assert int(raw_summary[seed]['eos'])==count['eos_before_96']+count['eos_at_96']
            counts.append(dict(seed=seed,physical_lines=line,unique_trajectories=len(set(seen)),direct_finish_records=0,**count))
            for cap in [False,True]:
                for tag in ('both','strict_only','explicit_only','neither'):
                    strata.append(dict(seed=seed,hit_96=cap,category=tag,**{k:cells[(cap,tag),k] for k in ['n','strict_correct','explicit_correct']}))
    for cap in [False,True]:
        for tag in ('both','strict_only','explicit_only','neither'):
            subset=[r for r in strata if r['seed']!='all' and r['hit_96']==cap and r['category']==tag]
            strata.append(dict(seed='all',hit_96=cap,category=tag,**{k:sum(r[k] for r in subset) for k in ['n','strict_correct','explicit_correct']}))
    counts.append(dict(seed='all',**{k:sum(r[k] for r in counts) for k in counts[0] if k!='seed'}))
    for r in counts:
        for k in ['hit_96','strict_parsed','length_only','hit_and_parsed']:
            r[k+'_pct']=100*r[k]/r['raw_rows']
    table('seed_counts.csv',counts);table('parse_strata.csv',strata)
    dump('training_fix_differences.json',repairs);table('inputs.csv',FILE_LOG);freeze_versions(metas)
if __name__=='__main__':
    from decimal import Decimal
    from fractions import Fraction
    main()

