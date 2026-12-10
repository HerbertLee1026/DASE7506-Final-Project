"""Reconcile recorded uses and reference scores, then freeze both ordered samples."""
from collections import Counter,defaultdict
import datetime,json,random,re,subprocess,zipfile
from common_ext import *
from data4 import records
from freeze4 import normalize
from grading import evaluate
from opd.data import read_split,prompt_ids
from transformers import AutoTokenizer

def freeze():
    assert not (D/'lock.json').exists()
    old=read(O/'lock.json'); parent=read(A/'protocol.lock.yaml')
    assert sha(O/'lock.json')==OLD_LOCK and sha(A/'protocol.lock.yaml')==PARENT
    external={}
    def identity(p,expected=None):
        h=sha(p); assert expected is None or expected==h,p
        external[str(p)]=h
        return h
    identity(O/'lock.json',OLD_LOCK);identity(A/'protocol.lock.yaml',PARENT)
    for f,h in old['files'].items(): identity(O/f,h)
    for f in ['scoring.py','sources/gsm_original.py','sources/lm_eval__tasks__gsm8k__gsm8k.yaml']:identity(A/f,parent['files'][f])
    identity(O/'phase4_generalization_report.md')
    arr=records(O/'SVAMP.json'); data={r['ID']:r for r in arr}
    identity(O/'SVAMP.json',old['source_sha']); src=read(O/'data_source.json')
    assert src['sha256']==old['source_sha']
    prev=read(O/'sample.json'); seen=prev['ids']; assert seen==old['sample_ids'] and len(seen)==len(set(seen))==200
    oldf=O/'svamp_predictions.jsonl.gz'
    identity(oldf,read(O/'verification.json')['prediction_sha256'])
    archive=compressed_rows(oldf); curves=defaultdict(dict)
    for q in archive:
        k,i=q['instance'],q['id']; assert i in seen and i not in curves[k] and q['lock']==OLD_LOCK
        gold=gold_decimal(data[i]['Answer']); assert q['answer']==gold and evaluate(q['text'],gold)==q['scores']
        curves[k][i]=q['scores']
    assert set(curves)==set(old['instances']) and all(list(g)==seen for g in curves.values()) and len(archive)==2000
    check={}
    historical=csvs(O/'paired_comparisons.csv');identity(O/'paired_comparisons.csv')
    for metric,expect in zip(METRICS,([4,13,9],[-5,3,-4])):
        def diff(s):
            return sum(int(curves[f'E6-{s}'][i][metric]['correct'])-int(curves['E0-42'][i][metric]['correct']) for i in seen)
        vals=[diff(s) for s in SEEDS]
        prior=next(x for x in historical if x['dataset']=='SVAMP' and x['metric']==metric and x['comparison']=='E6-E0' and x['row_type']=='seed_mean')
        assert vals==expect and abs(sum(vals)/6-float(prior['delta_pp']))<1e-9
        check[metric]=dict(net_correct_by_seed=vals,delta_pp=sum(vals)/6)
    dump(D/'historical_reconciliation.json',check)
    # Bound discovery to project experiment evidence. Raw public data and model caches
    # are not evidence that the individual items were used for development.
    projects=subprocess.check_output(['rg','--files','--hidden','--no-ignore','-g','!**/.git/**','-g','!**/.venv/**','-g','!**/.cache/**','-g','!**/runtime/**','-g','!**/cache/**'],cwd=P,text=True).splitlines()
    refs=[]; used=set(seen)
    for name in sorted(projects):
        p=P/name
        if p.is_relative_to(D) or not p.is_file(): continue
        if any(x in name.lower() for x in ('sealed','holdout','/test','official','blind_archive','/sources/','/review/','/returns/','/private/')):continue
        text_record=(p.suffix in ('.md','.py','.yaml') or ('svamp' in name.lower() and p.suffix in ('.json','.csv','.jsonl','.log','.txt')))
        if p.name=='SVAMP.json' or not text_record: continue
        # Skip only the raw source and duplicate containers. The original sample manifest has zero exclusions.
        matches=set(re.findall(r'(?<![\w-])chal-\d+(?![\w-])',p.read_text(errors='replace')))&data.keys()
        if matches:
            refs.append(dict(path=name,sha256=sha(p),n=len(matches),ids=sorted(matches)))
            used.update(matches)
    package=P/'phase4_generalization/OPD_Phase4_SVAMP_报告材料.zip'
    with zipfile.ZipFile(package) as z:
        names=z.namelist()
        saved=next(n for n in names if n.endswith('svamp_predictions.jsonl.gz'))
        import hashlib
        assert hashlib.sha256(z.read(saved)).hexdigest()==external[str(oldf)]
    cfg=read(P/'configs/phase1.json')
    trainids=read(A/'splits.json')['train_excluded'];assert len(set(trainids))==1000
    train=read_split(cfg['dataset'],'train'); gsm={normalize(train[i]['question']) for i in trainids}
    groups=defaultdict(list);excluded=[]
    for r in arr:
        i=r['ID']
        if any(not isinstance(r[k],str) or not r[k].strip() for k in ('Body','Question')):
            excluded.append([i,'invalid_input']);continue
        try:g=gold_decimal(r['Answer'])
        except (ValueError,ArithmeticError):excluded.append([i,'invalid_gold']);continue
        groups[normalize(user_text(r['Body'],r['Question']))].append((i,g))
    eligible=[]
    for t,g in groups.items():
        g.sort()
        if len({v for _,v in g})>1:excluded.extend([i,'conflicting_gold'] for i,_ in g);continue
        excluded.extend([i,'duplicate_full_text'] for i,_ in g[1:])
        if t in gsm:excluded.append([g[0][0],'GSM8K train overlap'])
        else:eligible.append(g[0][0])
    assert random.Random(42).sample(sorted(eligible),200)==seen
    already_text={normalize(user_text(data[i]['Body'],data[i]['Question'])) for i in used}
    pool=sorted(i for i in eligible if i not in used and normalize(user_text(data[i]['Body'],data[i]['Question'])) not in already_text)
    fresh=random.Random(42).sample(pool,200)
    assert len(set(seen+fresh))==400
    dump(D/'exposure.json',dict(prior_ids=sorted(used),explicit_project_refs=refs,other_used_ids=sorted(used-set(seen)),candidate_ids=pool,raw_population=len(data),base_eligible=len(eligible),duplicate_or_overlap=excluded,coverage='Project reports, source, plans, named SVAMP records, actual old inference and archived package. Fuzzy variants, undisclosed use outside the project and pretraining exposure unknown.'))
    sample={}
    for name,ids in [('seen',seen),('new',fresh)]:
        sample[name]=dict(ids=ids,input_sha256=[digest(user_text(data[i]['Body'],data[i]['Question'])) for i in ids])
    assert sample['seen']['input_sha256']==prev['input_sha256']
    dump(D/'sample.json',sample)
    allm=csvs(V/'model_checks.csv');ws=csvs(H/'weights.csv');legacy=read(O/'models.json')
    identity(V/'model_checks.csv');identity(H/'weights.csv');identity(V/'phase4_handoff.csv')
    models={};base=Path(cfg['student'])
    for key in MODELS:
        r=next(x for x in allm if x['instance']==key)
        w=next(x for x in ws if x['instance']==key)
        assert r['weight_sha256']==w['sha256'] and r['base']==str(base)
        is_base=key.startswith('E0-');ck=None if is_base else Path(w['path'])
        weight=base/'model.safetensors' if is_base else ck/'adapter_model.safetensors'
        h=sha(weight); assert h==r['weight_sha256']
        ch=None if is_base else sha(ck/'adapter_config.json')
        if ck:assert ck.name=='checkpoint-125' and r['active_adapter']=='default'
        prior_key=key.split('-')[0]+'-'+key.split('-')[-1]
        if '-384-' not in key: assert legacy[prior_key]['sha256']==h
        models[key]=dict(base=str(base),revision=r['base_revision'],checkpoint=str(ck) if ck else None,sha256=h,config_sha256=ch,gsm_predictions=r['predictions'],gsm_prediction_sha256=r['prediction_sha'])
    for f in ['tokenizer.json','tokenizer_config.json','config.json','generation_config.json','vocab.json','merges.txt']:
        identity(base/f)
    material={r['path']:r['sha256'] for r in csvs(H/'materials.csv')}
    for p in [P/'opd/model.py',P/'opd/data.py',base/'tokenizer.json',base/'tokenizer_config.json']:
        identity(p,material[str(p)])
    for name in ('state.json','data-00000-of-00001.arrow'):identity(Path(cfg['dataset'])/'train'/name,material[str(Path(cfg['dataset'])/'train'/name)])
    tok=AutoTokenizer.from_pretrained(str(base),local_files_only=True);assert digest(tok.chat_template)==old['template_sha']
    for case in read(O/'scorer_tests.json'):
        assert evaluate(case['completion'],case['raw_gold'])==case['actual']
    inp=read(O/'input_test.json');assert prompt_ids(tok,old['prompt'],user_text(inp['input']['Body'],inp['input']['Question']))==inp['input_ids']
    dump(D/'models.json',models)
    tasks=[['seen',k] for k in MODELS if '-384-' in k]+[['new',k] for k in MODELS]
    assert len(tasks)==19
    hist=read(O/'resources.json')['npu_wall_s'];forecast=hist/10*len(tasks)*1.25+45
    assert forecast<1800;guard()
    dump(D/'preflight.json',dict(estimate_s=forecast,limit_s=1800,old_seconds=hist,model_sample_instances=len(tasks),expected_new_predictions=3800,prior_predictions=2000,space=usage(),wall_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    filenames=['plan.yaml','common_ext.py','freeze.py','worker_ext.py','controller.py','run','sample.json','exposure.json','models.json','preflight.json','historical_reconciliation.json']
    lock=dict(old_lock=OLD_LOCK,parent_sha=PARENT,source_sha=old['source_sha'],template_sha=old['template_sha'],prompt=old['prompt'],generation=old['generation'],instances=MODELS,task_order=tasks,sample_ids={k:v['ids'] for k,v in sample.items()},batches=[96,96,8],seed=42,budget_seconds=1800,scoring='frozen gsm_original and explicit',files={f:sha(D/f) for f in filenames},external_files=external,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    dump(D/'lock.json',lock);(D/'lock.sha256').write_text(sha(D/'lock.json')+'\n')
    print('frozen',sha(D/'lock.json'),len(pool),check,forecast,flush=True)
if __name__=='__main__':freeze()

