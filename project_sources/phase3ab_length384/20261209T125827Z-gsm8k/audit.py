"""CPU-only GSM8K audit. Read frozen validation and training artifacts only."""
import csv
import gzip
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

D = Path(__file__).resolve().parent
P = D.parents[1]
A = P / 'phase3a/20261207T123632Z-gsm8k'
B = P / 'phase3b/20261208T134457Z-gsm8k-blind'
H = P / 'phase2_length384/20261209T091620Z-gsm8k'
ERR = P / 'audit_scoring/20261209T082508Z-e6'
LOCK = 'd585cd0abf3dbd6f2b7a0a371ca3808e2a80b24b13e99a840b3fd96a9b80211f'
COL = ('historical', 'gsm_original', 'explicit')
SEEDS = (42, 123, 2026)
sys.path[:0] = [str(A), str(P), str(H)]
from shared import docs
from opd.data import prompt_ids
from scoring import score, numeric
from transformers import AutoTokenizer

def read(p):
    return json.loads(p.read_bytes())

def lines(p):
    with (gzip.open(p, 'rt') if p.suffix == '.gz' else p.open()) as f:
        for line in f:
            yield json.loads(line)

def csvs(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))

def table(name, rows, keys=None):
    with (D / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys or list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def packed(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':'))

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

manifest = {}
def evidence(p, ref=None):
    if p not in manifest:
        manifest[p] = sha(p)
    if ref is not None and manifest[p] != ref:
        raise ValueError(f'input checksum mismatch: {p}')
    return manifest[p]

def reason(sc):
    g, e = sc['gsm_original'], sc['explicit']
    if g['correct'] == e['correct']:
        return ''
    parts = []
    if g['value'] is None:
        parts.append('原始规则未匹配首个 #### 数字标记')
    elif g['value'] != g['reference']:
        parts.append(f"原始提取 {g['value']!r} 与金标字符串 {g['reference']!r} 不同")
        if numeric(g['value'].removesuffix('.')) == numeric(g['reference']):
            parts.append('剥去末尾句点后按精确数值相等')
    else:
        parts.append('首个 #### 数字字符串匹配金标')
    if e['value'] is None:
        parts.append('明确数值规则弃权（'+e['reason']+'），语义无法自动判定')
    else:
        parts.append(f"明确数值规则选取 {e['style']}，值 {e['value']}")
    return '。'.join(parts)

def collect():
    lockfile = A / 'protocol.lock.yaml'
    evidence(lockfile, LOCK)
    lock, split = read(lockfile), read(H / 'split.json')
    for filename, checksum in lock['files'].items():
        evidence(A / filename, checksum)
    required = ['config.json', 'method_comparison.csv', 'weights.csv', 'split.json',
                'technical_acceptance.csv','paired_comparisons.csv','materials.csv']
    for f in required: evidence(H/f)
    for f in ['summary.csv','weight_revisions.csv','evidence_index.csv','protocol_sources.md']:
        evidence(A/f)
    for f in ['phase2_erratum.md','audit_report.md','original/data.py','original/scoring.py']:
        evidence(ERR/f)
    sources = {r['path']:r['sha256'] for r in csvs(H/'materials.csv')}
    evidence(P/'opd/data.py',sources[str(P/'opd/data.py')])
    for path, expected in sources.items():
        if path == str(P/'opd/model.py') or path.startswith('${GSM8K_ROOT}/train/'):
            evidence(Path(path),expected)
    shutil.copyfile(lockfile,D/'protocol.lock.yaml')
    assert sha(D/'protocol.lock.yaml')==LOCK
    assert evidence(ERR/'original/data.py') == evidence(P/'opd/data.py')
    assert evidence(ERR/'original/scoring.py') == evidence(A/'scoring.py')
    cfg = read(H/'config.json')
    ids = lock['validation_ids']
    assert ids == split['validation'] and len(set(ids))==len(ids)==200
    assert len(set(split['train']))==1000 and set(split['train']).isdisjoint(ids)
    assert lock['primary']=='gsm_original' and lock['num_fewshot']==0
    assert not lock['generation']['do_sample'] and lock['generation']['max_new_tokens']==512
    assert cfg['base_config']['prompt']==lock['prompt'] and cfg['validation_protocol']==LOCK
    g=lock['generation']
    assert all(g[k]==v for k,v in dict(top_k=50,top_p=1.,temperature=1.,repetition_penalty=1.,pad_token_id=151643,use_cache=True).items())
    assert cfg['attention']=='eager' and cfg['precision']=='bfloat16' and cfg['eval_batch']==96
    corpus = docs(cfg['base_config']['dataset'],split['train']+ids)
    tok = {}
    revisions = {}
    prompts = {}
    for version in csvs(A/'weight_revisions.csv'):
        role=version['role']; base=Path(version['path'])
        revisions[role]=version
        evidence(base/'model.safetensors',version['weight_sha256'])
        evidence(Path(version['receipt']),version['receipt_sha'])
        for filename in ['tokenizer.json','tokenizer_config.json','config.json','generation_config.json']:
            evidence(base/filename,sources[str(base/filename)])
        tokenizer=AutoTokenizer.from_pretrained(str(base),local_files_only=True)
        tok[role]=tokenizer
        assert tokenizer.chat_template==lock['template'] and tokenizer.pad_token_id==151643
        prompts[role]={i:prompt_ids(tokenizer,lock['prompt'],corpus[i]['question']) for i in ids}
    old_index={r['path']:r['sha256'] for r in csvs(A/'evidence_index.csv')}
    old_sum={(r['instance'],r['column']):r for r in csvs(A/'summary.csv') if r['source']=='new_validation'}
    old_load={r['instance']:r for r in csvs(A/'load_checks.csv')}
    costs={(r['instance'],r['metric']):r for r in csvs(H/'method_comparison.csv') if r['row_type']=='seed'}
    per, disagree, summary, matrix, models, allmarks = [], [], [], [], [], {}
    failures=[]
    train=[]
    with gzip.open(D/'training_evidence.jsonl.gz','wt',encoding='utf8') as te:
        for src in csvs(H/'weights.csv'):
            label=src['instance']
            method,limit,seedtext=label.split('-'); seed=int(seedtext); limit=int(limit)
            if method not in ('E0','E1','E2','E5','E6'): continue
            old=src['source']=='historical'; key=f'{method}-{seed}'
            role='teacher' if method=='E1' else 'student'
            base=Path(revisions[role]['path']); tokenizer=tok[role]
            pred=Path(src['predictions']); location=Path(src['path'])
            assert src['protocol_sha']==LOCK
            checksum=evidence(pred,src['prediction_sha'])
            adapter=method not in ('E0','E1')
            active='default' if adapter else 'none'
            if adapter:
                assert location.name=='checkpoint-125'
                evidence(location/'adapter_model.safetensors',src['sha256'])
                ac=read(location/'adapter_config.json'); evidence(location/'adapter_config.json')
                assert ac['r']==8 and ac['lora_alpha']==16 and set(ac['target_modules'])=={'q_proj','v_proj'}
                assert ac['base_model_name_or_path']==str(base)
            else:
                assert location==base and src['sha256']==revisions[role]['weight_sha256']
            if old:
                spec=lock['models'][key]
                folder=Path(spec['run'])
                load=old_load[key]
                assert spec['weight_sha']==load['sha']==src['sha256']
                assert load['passed']=='True' and (load['activated'] or 'none')==active
                evidence(pred,old_index['rows/'+pred.name])
                historical=folder/'predictions.jsonl'; evidence(historical)
                original=list(lines(historical)); assert [v['row'] for v in original]==ids
                checked=str(A/'load_checks.csv')
            else:
                folder=pred.parent
                rec=read(folder/'reload_outputs.json'); eff=read(folder/'effective.json')
                for name in ['reload_outputs.json','effective.json','accepted.json']: evidence(folder/name)
                for fname, digest in eff['source_sha'].items(): evidence(H/fname,digest)
                assert eff['seed']==seed and eff['method']==method and eff['validation']==ids and eff['base']==str(base)
                assert rec['verified_token_identical']==200 and rec['prediction_sha']==checksum
                assert rec['weight_sha']==src['sha256'] and rec['batches']==[96,96,8]
                assert eff['config_sha']==evidence(H/'config.json') and read(folder/'accepted.json')['step']==125
                checked=str(folder/'reload_outputs.json')
            rs=list(lines(pred))
            models.append(dict(instance=label,experiment=src['experiment'],base=str(base),base_revision=revisions[role]['revision_from_cached_metadata'],weight_sha256=src['sha256'],active_adapter=active,step=125 if adapter else '',load_evidence=checked,predictions=str(pred),prediction_sha=checksum))
            marks={}; allmarks[label]=marks
            if [q['row'] for q in rs]!=ids: raise ValueError(f'{label} ID/order mismatch')
            for j,q in enumerate(rs):
                i=q['row']; seq=q['token_ids']; raw=tokenizer.decode(seq,skip_special_tokens=True)
                group=ids[j//96*96:j//96*96+96]
                width=max(len(prompts[role][k]) for k in group)
                context=prompts[role][i]; doc=corpus[i]; eos=lock['generation']['eos_token_id']
                checks = {
                    'alignment':q['question']==doc['question'] and q['gold_raw']==doc['answer'] and q['instance']==key and q['seed']==seed,
                    'input':q['input_ids']==context and q['input_width']==width and q['left_pad']==width-len(context),
                    'protocol':q['protocol_sha']==LOCK and (old or q['config_sha']==eff['config_sha']),
                    'decode':raw==q['raw'], 'length':len(seq)==q['length']<=512 and len(seq)>0 and q['hit_cap']==(len(seq)==512),
                    'stop':q['stopped_on_eos']==(seq[-1] in eos) and not set(seq[:-1]).intersection(eos) and (seq[-1] in eos or len(seq)==512)}
                sc=score(raw,doc['answer']); marks[i]=sc
                for col in COL:
                    checks[col]=all(sc[col][k]==q['scores'][col][k] for k in ('value','correct','reference','fragment'))
                    if sc[col]['span']:
                        a,b=sc[col]['span']; assert raw[a:b]==sc[col]['fragment']
                if old:
                    h=original[j]
                    checks['phase2_original']=h['raw']==raw and h['token_ids']==seq and h['correct']==sc['historical']['correct'] and h['answer']==sc['historical']['value'] and h['gold']==sc['historical']['reference'] and h['question']==doc['question']
                else:
                    checks['phase2_historical']=q['correct']==sc['historical']['correct'] and q['answer']==sc['historical']['value']
                for field, ok in checks.items():
                    if not ok: failures.append(dict(instance=label,row=i,source_line=j+1,check=field,path=str(pred)))
                entry=dict(instance=label,method=method,seed=seed,training_cap=limit or '',row=i,source=str(pred),source_line=j+1,raw_sha256=hashlib.sha256(raw.encode()).hexdigest(),question=doc['question'],gold=sc['gsm_original']['reference'],length=len(seq),hit_cap=q['hit_cap'],input_width=width,all_checks_passed=all(checks.values()))
                for col in COL: entry.update({col+'_'+k:sc[col][k] for k in ('value','correct')})
                per.append(entry)
                if sc['gsm_original']['correct']!=sc['explicit']['correct']:
                    d=dict(instance=label,method=method,seed=seed,row=i,question=doc['question'],gold=entry['gold'],answer_tail=raw[-480:],explanation=reason(sc),source=str(pred),source_line=j+1)
                    for col in ('gsm_original','explicit'):
                        z=sc[col]
                        d.update({col+'_'+k:z.get(k) for k in ('fragment','value','reference','correct','reason')})
                        d[col+'_span']=packed(z['span']); d[col+'_candidates']=packed(z.get('candidates',[]))
                    disagree.append(d)
            base_row=dict(instance=label,method=method,seed=seed)
            for col in COL:
                n=len(rs); flags=[s[col] for s in marks.values()]
                correct=sum(s['correct'] for s in flags); parsed=sum(s['value'] is not None for s in flags)
                rr=costs[label,col]; assert (correct,parsed)==(int(rr['correct']),int(rr['extracted']))
                if old:
                    rr=old_sum[key,col]; assert (correct,parsed)==(int(rr['correct']),int(rr['parsed']))
                cap=sum(q['hit_cap'] for q in rs); ne=sum(q['stopped_on_eos'] for q in rs)
                fmt=sum(s['historical']['value'] is not None for s in marks.values())
                summary.append(dict(**base_row,source='new_validation' if old else 'phase2_384_validation',column=col,expected_n=200,n=n,complete=n==200,correct=correct,parsed=parsed,correct_pct=100*correct/n,parsed_pct=100*parsed/n,correct_of_parsed_pct=100*correct/parsed if parsed else 'NA',strict_format_n=fmt,strict_format_pct=fmt/2,hit_cap_n=cap,hit_cap_pct=cap/2,length_stop_n=n-ne,eos_n=ne,unknown_stop_n=0,semantic_completion='unadjudicated',missing=200-n))
            states=Counter((s['gsm_original']['correct'],s['explicit']['correct']) for s in marks.values())
            matrix.append(dict(**base_row,n=len(rs),both_right=states[True,True],gsm_only=states[True,False],explicit_only=states[False,True],both_wrong=states[False,False],gsm_unparsed=sum(s['gsm_original']['value'] is None for s in marks.values()),explicit_unparsed=sum(s['explicit']['value'] is None for s in marks.values()),both_unparsed=sum(s['explicit']['value'] is None and s['gsm_original']['value'] is None for s in marks.values()),missing=200-len(rs)))
            if method in ('E5','E6'):
                train.extend(training(folder,label,seed,limit,split,corpus,tokenizer,te,costs))
    table('failures.csv',failures,['instance','row','source_line','check','path'])
    if failures: raise ValueError(f'{len(failures)} unresolved checks; see failures.csv')
    assert len(per)==3400 and len(allmarks)==17 and len(train)==12
    table('validation_by_question.csv',per);table('scorer_disagreements.csv',disagree)
    table('scorer_counts.csv',matrix);table('summary.csv',summary);table('training_counts.csv',train)
    table('model_checks.csv',models)
    return ids, allmarks

def training(folder,label,seed,limit,split,corpus,tokenizer,output,costs):
    ctx=folder/'contexts.jsonl'; result=read(folder/'result.json')
    evidence(folder/'result.json');evidence(ctx,result['trajectory_hash'])
    count=Counter(); seen=[]
    for batch,b in enumerate(lines(ctx),1):
        for i,seq in zip(b['rows'],b['tokens'],strict=True):
            seen.append(i); doc=corpus[i]; raw=tokenizer.decode(seq,skip_special_tokens=True)
            full=score(raw,doc['answer'])
            before=score(tokenizer.decode(seq[:96],skip_special_tokens=True),doc['answer']) if len(seq)>96 else full
            assert 0<len(seq)<=limit
            count.update(dict(n=1,token_count=len(seq),hit_cap=len(seq)==limit))
            item=dict(instance=label,seed=seed,row=i,step=batch,source=str(ctx),n_tokens=len(seq),hit_cap=len(seq)==limit,tail=raw[-220:])
            for col in COL:
                final=full[col]; short=before[col]
                count[col+'_parsed']+=final['value'] is not None
                count[col+'_correct']+=final['correct']
                item[col+'_value']=final['value']; item[col+'_correct']=final['correct']
                if col=='explicit':
                    item['explicit_span']=final['span']; item['explicit_fragment']=final['fragment']
                    item['prefix96_value']=short['value']; item['prefix96_correct']=short['correct']
                    count['prefix96_parsed']+=short['value'] is not None
                    count['prefix96_correct']+=short['correct']
                    count['gained_parse_after96']+=short['value'] is None and final['value'] is not None
                    count['lost_parse_after96']+=short['value'] is not None and final['value'] is None
            output.write(packed(item)+'\n')
    assert seen==split['order'][str(seed)] and count['token_count']==result['train_tokens']
    for col in COL:
        ref=costs[label,col]
        assert (count[col+'_parsed'],count[col+'_correct'])==(int(ref['train_parsed']),int(ref['train_correct']))
    return [dict(instance=label,method=label[:2],training_cap=limit,seed=seed,**count)]

def archive():
    originals=[A/'blind_review.jsonl',*(A/'review').glob('*'),*(B/'handoff').glob('*.zip'),B/'private/sampling.csv',B/'reviewer_instructions.txt']
    assert len({x['blind_id'] for x in lines(A/'blind_review.jsonl')})==60
    for src in originals:
        dest=D/'blind_archive'/src.relative_to(P)
        dest.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(src,dest)
        assert sha(dest)==evidence(src)
    return len(originals)

if __name__=='__main__':
    sys.modules['audit']=sys.modules[__name__]
    ids,marks=collect()
    from comparisons import compute
    compute(ids,marks)
    archive()
    f4=P/'phase4_generalization/20261208T163352Z-svamp'
    for name in ['models.json','verification.json','lock.json']: evidence(f4/name)
    old_models={r['sha256'] for r in read(f4/'models.json').values()}
    next_rows=[dict(instance=r['instance'],checkpoint_sha=r['weight_sha256'],in_prior_svamp_weight_manifest=r['weight_sha256'] in old_models,prior_manifest=str(f4/'models.json')) for r in csvs(D/'model_checks.csv') if '-384-' in r['instance']]
    table('phase4_handoff.csv',next_rows)
    table('input_hashes.csv',[dict(path=str(p),sha256=h) for p,h in sorted(manifest.items())])
    from reports import render
    render()

