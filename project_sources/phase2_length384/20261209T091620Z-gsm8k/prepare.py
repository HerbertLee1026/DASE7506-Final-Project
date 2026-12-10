from shared import *
import random,shutil,subprocess,yaml
from dulwich.repo import Repo
from transformers import AutoTokenizer
def main():
 cfg=read(P/'configs/phase1.json');plan=yaml.safe_load((H/'phase2_experiment_plan.yaml').read_text());lock=read(A/'protocol.lock.yaml');assert sha(A/'protocol.lock.yaml')==LOCK
 inputs=[]
 def pin(p,expected=None):
  h=sha(p);assert not expected or h==expected,p;inputs.append(dict(path=str(p),sha256=h,bytes=p.stat().st_size));return h
 for p in [H/'phase2_experiment_plan.yaml',H/'phase2_report.md',H/'engine.py',P/'opd/model.py',P/'opd/loss.py',P/'opd/experiment.py',P/'opd/data.py',A/'protocol.lock.yaml',A/'summary.csv',AUD/'audit_report.md',AUD/'phase2_erratum.md',AUD/'seed_counts.csv']:pin(p)
 asset=P/plan['assets'];inv=read(asset/'assets.json');rawsplit=read(asset/'split.json')
 for role,root in [('student',cfg['student']),('teacher',cfg['teacher']),('dataset',cfg['dataset'])]:
  for n,r in inv[role].items():
   if role=='dataset' and not n.startswith('train/'):continue
   pin(Path(root)/n,r['sha256'])
 train=rawsplit['train_ids'][:1000];val=rawsplit['validation_ids']+rawsplit['train_ids'][1000:1168]
 assert val==lock['validation_ids'] and len(set(train))==1000 and len(set(val))==200 and not set(val)&set(train)
 data=docs(cfg['dataset'],train+val)
 selected=random.Random(42).sample(train,200);orders={}
 for seed in plan['seeds']:
  ids=train.copy();random.Random(seed).shuffle(ids);orders[str(seed)]=ids
 s=dict(train=train,validation=val,probe=selected,order=orders)
 dump(D/'split.json',s)
 for n in ('scoring.py','sources/gsm_original.py','device.py'):pin(A/n,lock['files'][n])
 t=AutoTokenizer.from_pretrained(cfg['student'],local_files_only=True);tt=AutoTokenizer.from_pretrained(cfg['teacher'],local_files_only=True)
 assert t.get_vocab()==tt.get_vocab() and t.chat_template==tt.chat_template==lock['template'] and lock['prompt']==cfg['prompt']
 assert lock['num_fewshot']==0 and lock['generation']['max_new_tokens']==512
 idx={r['path']:r['sha256'] for r in csvs(A/'evidence_index.csv')};hist={};old=[]
 summary={(r['instance'],r['column']):r for r in csvs(A/'summary.csv') if r['source']=='new_validation'}
 for k,spec in lock['models'].items():
  ck=spec['checkpoint'];rr=Path(spec['run']);f=A/'rows'/f'{k}.jsonl'
  pin(f,idx[f'rows/{k}.jsonl']);pred=list(rows(f));assert [q['row'] for q in pred]==val
  if ck:pin(Path(ck)/'adapter_model.safetensors',spec['weight_sha'])
  hist[k]=dict(weight=str(ck or spec['base']),sha256=spec['weight_sha'],run=str(rr),predictions=str(f))
  for q in pred:
   i=q['row'];assert q['question']==data[i]['question'] and q['gold_raw']==data[i]['answer'] and q['protocol_sha']==LOCK
   assert q['raw']==t.decode(q['token_ids'],skip_special_tokens=True)
   sc=marks(q['raw'],q['gold_raw']);assert all(sc[c]['correct']==q['scores'][c]['correct'] and sc[c]['value']==q['scores'][c]['value'] for c in COL)
  for c in COL:
   num=sum(q['scores'][c]['correct'] for q in pred);parsed=sum(q['scores'][c]['value'] is not None for q in pred)
   assert (num,parsed)==tuple(int(summary[k,c][x]) for x in ('correct','parsed'))
   old.append(dict(instance=k,column=c,correct=num,parsed=parsed,n=len(pred)))
  method,seed=k.split('-')
  if method in ('E5','E6'):
   result=read(rr/'result.json');meta=read(rr/'meta.json');assert meta['inputs']['train']==orders[seed] and meta['inputs']['evaluate']==val and result['steps']==125
   hist[k].update(initial_adapter=result['initial_adapter'],historical_s=meta['elapsed'],historical_train_s=result['physical_train_s'])
 check={(r['instance'],r['column']):r['correct'] for r in old}
 assert [check[k,c] for k in ('E0-42','E1-42') for c in COL[:2]]==[0,54,32,34]
 count=next(r for r in csvs(AUD/'seed_counts.csv') if r['seed']=='all')
 assert (count['raw_rows'],count['hit_96'],count['strict_parsed'],count['strict_correct'])==('3000','2830','23','15')
 scan={r['seed']:[0,0,0,0] for r in csvs(AUD/'seed_counts.csv') if r['seed']!='all'}
 for q in rows(AUD/'training_rows.jsonl.gz'):
  v=scan[str(q['seed'])];v[0]+=1;v[1]+=len(q['token_ids'])==96;v[2]+=q['scores']['historical']['parsed'];v[3]+=q['scores']['historical']['correct']
 assert [sum(z) for z in zip(*scan.values())]==[3000,2830,23,15]
 for seed,tot in scan.items():
  r=hist['E6-'+seed];rr=Path(r['run']);pin(rr/'contexts.jsonl',read(rr/'result.json')['trajectory_hash'])
  seq=[x for b in rows(rr/'contexts.jsonl') for x in b['tokens']];assert len(seq)==tot[0] and sum(len(x)==96 for x in seq)==tot[1]
 dump(D/'historical_models.json',hist);table(D/'historic_validation.csv',old);table(D/'materials.csv',inputs)
 rs=[list(rows(Path(hist[k]['predictions']))) for k in ('E0-42','E1-42')]
 review=[]
 for a,b in zip(*rs,strict=True):
  def side(x):return dict(text=x['raw'],scores={c:x['scores'][c] for c in COL[:2]})
  if any(a['scores'][c]['correct']!=b['scores'][c]['correct'] for c in COL[:2]):review.append(dict(id=a['row'],question=a['question'],gold=a['gold_raw'],student=side(a),teacher=side(b)))
 dump(D/'baseline_disagreements.json',review)
 assert plan['budgets']['device_count']==1 and shutil.disk_usage(D).free/2**30>=35
 cfg384={**plan,'rollout_max':384,'methods_to_train':['E6','E5'],'official_test':False,'validation_protocol':LOCK,'seeds':[42,123,2026],'checkpoint_selection':'step 125','validation_replay':'all 200 in live LoRA and all 200 after clean reload','score_columns':list(COL),'phase2_git':Repo(str(H)).head().decode(),'phase1_git':Repo(str(P)).head().decode(),'split_sha256':sha(D/'split.json'),'base_config':cfg,'limits':dict(stage_hours=10,per_job_s=3600,disk_gib=150,min_free_gib=35),'historical_96_E6':scan}
 dump(D/'config.json',cfg384);dump(D/'preflight.json',dict(time=now(),free_bytes=shutil.disk_usage(D).free,device_map=subprocess.check_output(['npu-smi','info','-m'],text=True),npu_info=subprocess.check_output(['npu-smi','info'],text=True),history=scan,validation_baselines={k:[check[k,c] for c in COL] for k in ('E0-42','E1-42')},initial_estimate_s=sum(r['historical_train_s']*4+180 for r in hist.values() if 'historical_train_s' in r),ready=True))
if __name__=='__main__':main()

