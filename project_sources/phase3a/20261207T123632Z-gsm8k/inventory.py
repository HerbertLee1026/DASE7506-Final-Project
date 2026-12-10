import re,random,unicodedata
from collections import defaultdict,Counter
from statistics import mean
from io3 import *
from dulwich.repo import Repo
from opd.data import read_split
import pyarrow as pa
lock=read(PH/'locks/test.json');norm=lambda s:' '.join(unicodedata.normalize('NFKC',s).lower().split())
allruns=csvs(PH/'all_experiments.csv'); inv=[]; dif=[]; checks=[]; roster={}; seen=set()
def item(p,role,ver='',expected=None):
 p=Path(p); h=sha(p) if p.is_file() else None
 status='missing' if h is None else 'different' if expected and h!=expected else 'ok'
 if status!='ok':dif.append(f'{role}: {p} {status}')
 if (str(p),role,ver) not in seen:
  inv.append(dict(role=role,version=ver,path=str(p),bytes=p.stat().st_size if h else None,sha256=h,expected=expected,status=status));seen.add((str(p),role,ver))
 return status=='ok'
for f in ['phase2_report.md','all_experiments.csv','stage_timing_summary.csv','phase2_experiment_plan.yaml','locks/test.json','locks/split-integrity.json','locks/leakage.json','products/final_audit.json','logs/controller-01.log']:
 item(PH/f,'phase2 record','P2',lock['protocol'] if f.endswith('plan.yaml') else None)
for name in ['split.json','assets.json','compatibility.json']:item(AS/name,'phase1 assets',AS.name)
pinned=read(AS/'assets.json');roles={}
for role,entries in pinned.items():roles[role]=all([item(Path(CFG[role])/f,role,'P1 pinned content',v['sha256']) for f,v in entries.items()])
def gitmatch(repo,ver,rel):
 rp=Repo(str(repo));obj=rp[ver.encode()];tree=rp[obj.tree]
 for comp in rel.split('/'):tree=rp[tree[comp.encode()][1]]
 return hashlib.sha256(tree.data).hexdigest()
for r in allruns:
 if r['phase']!='2' or r['stage'] not in ('train','baseline','test'):continue
 f=P/r['path'];m=read(f/'meta.json');key=r['method']+'-'+r['seed'];v=r['git']
 assert (m['id'],m['git'],m['status'])==(r['id'],v,'passed')
 for n in ['meta.json','result.json','predictions.jsonl','timing.jsonl','npu.jsonl']:item(f/n,r['stage']+' '+key,v)
 for repo,rev,name in [(P,m['phase1_git'],'opd/data.py'),(P,m['phase1_git'],'opd/model.py'),(PH,v,'engine.py')]:
  item(repo/name,'executed source',rev,gitmatch(repo,rev,name))
 logmatches=[p for p in (PH/'logs').glob('*.log') if p.stat().st_size<4_000_000 and ('RUN '+str(f)) in p.read_text(errors='replace')]
 for p in logmatches:item(p,'loading console '+key,v)
 result=read(f/'result.json');e=result.get('validation',result.get('evaluation'));pred=f/'predictions.jsonl'
 if not pred.exists():n=None
 else:
  with pred.open('rb') as stream:n=sum(1 for _ in stream)
 assert e['n']==int(r['questions']) and e['correct']==int(r['correct']) and e['parsed']==int(r['extracted'])
 if n!=e['n']:dif.append(f'{key}/{r["stage"]} incomplete predictions: {n}')
 checks.append(dict(instance=key,split='test' if r['stage']=='test' else 'validation',n=e['n'],line_count=n,correct=e['correct'],parsed=e['parsed'],cap=e['hit_cap'],evidence='result+CSV+physical line count; no test content decoded'))
 if r['stage']=='test':continue
 ck=f/r['checkpoint'] if r['checkpoint'] else None; role='teacher' if key.startswith('E1-') else 'student'
 ok=roles[role]
 if ck:
  assert ck.name==result['checkpoint']=='checkpoint-125'
  ok=item(ck/'adapter_model.safetensors','adapter '+key,v,lock['checkpoints'][key]) and ok
  ok=item(ck/'adapter_config.json','adapter config '+key,v) and ok
 else:ok=ok and lock['checkpoints'][key]==m['model_sha'][role]
 roster[key]=dict(base=CFG[role],checkpoint=str(ck) if ck else None,run=str(f),weight_sha=lock['checkpoints'][key],available=ok,historical_rows=n==200,git=v,phase1_git=m['phase1_git'])
table(D/'inventory.csv',inv);table(D/'history_counts.csv',checks);dump(D/'roster.json',roster)
split=read(AS/'split.json');train=split['train_ids'][:1000];val=split['validation_ids']+split['train_ids'][1000:1168]
for spec in roster.values():
 inp=read(Path(spec['run'])/'meta.json')['inputs']; assert inp['evaluate']==val and set(inp['train'])<=set(train)
trainrows=read_split(CFG['dataset'],'train')
# Only the question column of the official data is converted to Python.
testroot=Path(CFG['dataset'])/'test';questions=[]
for blob in read(testroot/'state.json')['_data_files']:
 with pa.memory_map(str(testroot/blob['filename']),'r') as f:questions+=pa.ipc.open_stream(f).read_all()['question'].to_pylist()
texts=[norm(r['question']) for r in trainrows];official=[norm(q) for q in questions]
def grams(s):
 s=s.split();return frozenset(tuple(s[i:i+5]) for i in range(max(0,len(s)-4)))
index=defaultdict(list);stored=[];known=set()
def remember(s):
 known.add(s);g=grams(s);j=len(stored);stored.append(g)
 for term in g:index[term].append(j)
for s in [texts[i] for i in train+val]+official:remember(s)
def overlaps(s):
 if s in known:return True
 g=grams(s);hits=Counter(i for term in g for i in index.get(term,()))
 return any(n/(len(g)+len(stored[i])-n)>=.8 for i,n in hits.items())
pool=sorted(set(range(len(texts)))-set(train+val));random.Random(731907).shuffle(pool)
chosen=[];skipped=0
for i in pool:
 if overlaps(texts[i]):skipped+=1;continue
 chosen.append(i);remember(texts[i])
 if len(chosen)==532:break
assert len(chosen)==532 and len(set(train+val+chosen))==1732
dump(D/'splits.json',dict(validation=val,development=chosen[:32],sealed=chosen[32:],train_excluded=train,seed=731907,algorithm='sorted candidate IDs; Python Random.shuffle; sequential exclusion of exact NFKC lowercase whitespace and 5-word shingle Jaccard >=0.8 against train+val+official+chosen',excluded_during_draw=skipped,project_examples='0-shot; P1 probes first two old training IDs and first validation IDs; covered by exclusions',dataset_sha=sha(AS/'assets.json'),official_order_sha=digest(json.dumps(lock['test_ids'])),text_sha={str(i):digest(trainrows[i]['question']) for i in train+val+chosen}))
target={'E0':(0,0),'E1':(15,13.72),'E2':(42.5,33.74),'E3':(7.83,5.33),'E4':(5,5.28),'E5':(5.83,4.12),'E6':(4.33,3.03)}
for meth,(valacc,testacc) in target.items():
 for spl,ref in [('validation',valacc),('test',testacc)]:
  sub=[r for r in checks if r['instance'].split('-')[0]==meth and r['split']==spl];acc=mean(100*r['correct']/r['n'] for r in sub)
  if abs(ref-acc)>.005:dif.append(f'{meth} {spl} {acc} vs {ref}')
(D/'discrepancies.md').write_text('# 历史对账\n\n'+('\n'.join(dif) if dif else '七组验证与测试计数按种子等权复算后均与来源表一致。')+'\n\n逐实例原始计数和行数见 history_counts.csv。测试只校验清单、文件哈希、行数及已存汇总。数据文件没有历史逐预测哈希的，以本次指纹登记。Phase 2 报告列出的个别官方案例排除于规则开发。训练轨迹上限与评估停止分属不同运行。\n')
print('inventory',len(inv),'instances',len(roster),'differences',dif)
