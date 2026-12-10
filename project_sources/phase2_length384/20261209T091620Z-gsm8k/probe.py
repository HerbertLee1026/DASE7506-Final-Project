from shared import *
import torch,torch_npu,gc,shutil
from opd.model import tokenizer,model,generate
from opd.data import prompt_ids
from opd.experiment import seed_all
from phase2.engine import groups
def main():
 assert read(D/'preflight.json')['ready'];cfg=read(D/'config.json');c=cfg['base_config'];sel=read(D/'split.json')['probe']
 f=D/'probe';f.mkdir(exist_ok=True); torch.npu.set_device(0)
 data=docs(c['dataset'],sel);tok=tokenizer(c['student'])
 times={};start=time.monotonic()
 for role in ('student','teacher'):
  fn=f/f'{role}.jsonl';saved=list(rows(fn)) if fn.exists() else []
  assert [q['row'] for q in saved]==sel[:len(saved)] and len(saved)%8==0
  seed_all(42);net=model(c[role],torch.device('npu',0),c,lora=role=='student')
  eos=net.generation_config.eos_token_id;assert eos==[151645,151643]
  for j,g in enumerate(groups(sel,8)):
   if j*8<len(saved):continue
   ps=[prompt_ids(tok,c['prompt'],data[i]['question']) for i in g];torch.npu.manual_seed(4200000+j)
   tick=time.monotonic();out=generate(net,ps,tok.pad_token_id,eos,384,True);torch.npu.synchronize();dt=time.monotonic()-tick
   for i,seq in zip(g,out,strict=True):
    assert 0<len(seq)<=384 and not set(seq[:-1]).intersection(eos)
    gold=data[i]['answer'];full=tok.decode(seq,skip_special_tokens=True);prefix=tok.decode(seq[:96],skip_special_tokens=True)
    put(fn,dict(row=i,role=role,batch=j,seed=42,token_ids=seq,raw=full,raw96=prefix,gold_raw=gold,scores96=marks(prefix,gold),scores384=marks(full,gold),length=len(seq),at96=len(seq)>=96,at384=len(seq)==384,eos=seq[-1] in eos,finish='eos' if seq[-1] in eos else 'length'))
   put(f/'batches.jsonl',dict(role=role,batch=j,seconds=dt,peak_b=torch.npu.max_memory_allocated(),n=len(g)))
   if j==0:
    times[role]=dt
    h=read(D/'preflight.json')['initial_estimate_s'];operation=max(h,6*(125*(times.get('student',dt)*1.25+1)+180))
    dump(f/'budget.json',dict(first_batches_s=times,estimated_probe_seconds=sum(times.values())*25*(2 if len(times)==1 else 1),estimated_six_training_eval_seconds=operation,per_job_limit_s=3600,stage_limit_s=36000,disk_limit_gib=150,free_gib=shutil.disk_usage(D).free/2**30,rule='seed continuation uses measured time, free storage and technical checks only, no accuracy selection'))
   print(role,j+1,len(seq),round(dt,2),flush=True)
  del net;gc.collect();torch.npu.empty_cache()
 result=[]
 for role in ('student','teacher'):
  qs=list(rows(f/f'{role}.jsonl'));assert [q['row'] for q in qs]==sel
  for col in COL:
   a=[q['scores96'][col] for q in qs];b=[q['scores384'][col] for q in qs]
   result.append(dict(role=role,column=col,n=200,parsed96=sum(x['value'] is not None for x in a),parsed384=sum(x['value'] is not None for x in b),newly_parsed=sum(x['value'] is None and y['value'] is not None for x,y in zip(a,b)),lost_parse=sum(x['value'] is not None and y['value'] is None for x,y in zip(a,b)),correct96=sum(x['correct'] for x in a),correct384=sum(x['correct'] for x in b),wins=sum(not x['correct'] and y['correct'] for x,y in zip(a,b)),losses=sum(x['correct'] and not y['correct'] for x,y in zip(a,b)),eos_by_96=sum(q['eos'] and q['length']<=96 for q in qs),early_eos_before_384=sum(q['eos'] and q['length']<384 for q in qs),hit384=sum(q['at384'] for q in qs),eos_at384=sum(q['eos'] and q['at384'] for q in qs)))
 table(f/'summary.csv',result);dump(f/'passed.json',dict(time=now(),rows=400,seconds=time.monotonic()-start))
if __name__=='__main__':main()

