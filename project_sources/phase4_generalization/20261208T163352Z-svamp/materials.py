import math
from common4 import *
def main():
 assert sha(A/'protocol.lock.yaml')==PARENT
 lock=read(A/'protocol.lock.yaml');idx={r['path']:r['sha256'] for r in csvs(A/'evidence_index.csv')}
 inv=[];spec={};errors=[]
 def check(p,ref,label,required=True):
  p=Path(p);h=sha(p) if p.is_file() else None;ok=bool(ref and h==ref)
  inv.append(dict(material=label,path=str(p),sha256=h,expected=ref,bytes=p.stat().st_size if h else None,ok=ok))
  if required and not ok:raise RuntimeError(f'critical input mismatch: {p}')
  return ok
 for n in ('protocol.lock.yaml','summary.csv','scoring.py','sources/gsm_original.py','sources/lm_eval__tasks__gsm8k__gsm8k.yaml','io3.py','device.py','splits.json','roster.json','evaluation_cost.csv','inventory.csv'):
  check(A/n,PARENT if n=='protocol.lock.yaml' else lock['files'].get(n,idx[n]),'3A source')
 trainroot=Path(read(P/'configs/phase1.json')['dataset'])/'train'
 for x in csvs(A/'inventory.csv'):
  p=Path(x['path'])
  if x['role']=='student' or (x['role']=='dataset' and p.parent==trainroot) or (x['role']=='executed source' and p in (P/'opd/model.py',P/'opd/data.py')):
   check(p,x['sha256'],x['role'])
 for k in KEYS:
  m=lock['models'][k];assert m==read(A/'roster.json')[k] and m['base']==lock['models']['E0-42']['base']
  check(A/'rows'/f'{k}.jsonl',idx['rows/'+k+'.jsonl'],'GSM8K new_validation')
  ck=m['checkpoint'];ok=True;configh=None
  if ck:
   p=Path(ck);cfg=p/'adapter_config.json';ref=next((r['sha256'] for r in csvs(A/'inventory.csv') if r['path']==str(cfg)),None)
   ok1=check(cfg,ref,k+' config',False);ok2=check(p/'adapter_model.safetensors',m['weight_sha'],k+' weights',False)
   ok=ok1 and ok2
   if ok:
    c=read(cfg);ok=p.name=='checkpoint-125' and c['base_model_name_or_path']==m['base'] and c['r']==8 and c['lora_alpha']==16 and set(c['target_modules'])=={'q_proj','v_proj'}
    configh=ref
   if not ok:errors.append(k+' adapter unavailable or inconsistent')
  else:assert k=='E0-42' and sha(Path(m['base'])/'model.safetensors')==m['weight_sha']
  spec[k]=dict(base=m['base'],checkpoint=ck,sha256=m['weight_sha'],config_sha256=configh,available=ok)
 table(D/'materials.csv',inv);dump(D/'models.json',spec)
 times={v['instance']:float(v['wall_interval_s_measured_to_file_write']) for v in csvs(A/'evaluation_cost.csv')}
 total=sum(times[k] for k in KEYS if spec[k]['available'])
 budget=dict(available=[k for k in KEYS if spec[k]['available']],missing=errors,historical_wall_s=total,estimate_s=1.25*total+45,limit_s=1800,initial_allocated_empty_directory=4096,initial_file_bytes=0,observed_storage=space())
 dump(D/'preflight.json',budget);print(json.dumps(budget));assert budget['estimate_s']<1800;guard()
if __name__=='__main__':main()

