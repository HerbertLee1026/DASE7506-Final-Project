import sys,datetime,statistics
from io3 import *
from scoring import score,COLUMNS
from opd.data import read_split
sys.path.insert(0,str(D/'scorer_tests'));from check import refs
assert read(D/'scorer_tests/differences.json')==[] and len(read(D/'scorer_tests/results.json'))==len(read(D/'scorer_tests/expectations.json'))*5
s=read(D/'splits.json');spec=read(D/'roster.json')
for p in (P/'runs').glob('*/inputs.json'):
 x=read(p)
 for k in ['train','validation']:
  if k in x:assert set(x[k])<=set(s['train_excluded']+s['validation'])
for kth,desc in [('development','dev'),('sealed','reserved'),('validation','validation')]:assert len(set(s[kth]))==len(s[kth])
docs=read_split(CFG['dataset'],'train');dev=rows(D/'rows/development.jsonl');check=[]
for x in dev:
 ref=docs[x['row']]['answer'];sc=score(x['raw'],ref);up=refs(x['raw'],ref)
 assert all((sc[k]['value'],sc[k]['correct'])==u for k,u in zip(COLUMNS[:4],up,strict=True))
 check.append(dict(instance=x['instance'],row=x['row'],layout=x['layout'],values=sc))
dump(D/'scorer_tests/development.json',check)
tok=read(Path(CFG['student'])/'tokenizer_config.json');sample=dev[0]
fs=['io3.py','scoring.py','budget.py','device.py','run','freeze.py','inventory.py','scorer_tests/check.py','scorer_tests/expectations.json','scorer_tests/results.json','scorer_tests/development.json','probe_plan.json','load_checks.csv','numerics.jsonl','roster.json','splits.json','receipts/probes_passed.json','receipts/environment.json','sources/manifest.json','inventory.csv']+['sources/'+n for n in read(D/'sources/manifest.json')]
for f in ['protocol.lock.yaml','protocol.lock.sha256']:assert not (D/f).exists()
dump(D/'protocol.lock.yaml',dict(locked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),audit=D.name,files={n:sha(D/n) for n in fs},historical_lock_sha=sha(PH/'locks/test.json'),instances=list(spec),models=spec,validation_ids=s['validation'],order='same fixed validation order, 96+96+8',num_fewshot=0,prompt=CFG['prompt'],template=tok['chat_template'],template_sha=digest(tok['chat_template']),generation=sample['generation_config'],semantics='left padding, explicit attention mask, HF generated position IDs, slice at actual input width, trim through first EOS, skip specials; no string stop',forward='BF16 eager, eval/inference_mode, clean base and unmerged PEFT default',primary='gsm_original',longitudinal='historical',columns=COLUMNS,denominators=['all expected 200 (complete only)','observed for partial','parsed for conditional'],paired_bootstrap=dict(seed=731908,B=4000,unit='paired question within instance'),budget=read(D/'probe_plan.json'),failure='append failures and charge time; only fill absent IDs under same lock; quarantine unidentified weights or nonfinite/unstable forward; unexplained common entry blocks formal',test_policy='no historical test rescore; independent holdout sealed'))
(D/'protocol.lock.sha256').write_text(sha(D/'protocol.lock.yaml')+'\n')
print(sha(D/'protocol.lock.yaml'))
