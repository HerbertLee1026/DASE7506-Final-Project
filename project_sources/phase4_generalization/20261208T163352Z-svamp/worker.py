"""One inference-only process; one student instance in device memory at a time."""
import time
started=time.monotonic()
import sys,os,gc,subprocess,importlib.metadata as md
import torch,torch_npu
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import PeftModel,get_peft_model_state_dict
from safetensors.torch import load_file
from opd.model import generate
from opd.data import prompt_ids
from grading import evaluate
from data4 import records
from common4 import *
DEADLINE=float(os.environ['P4_MONOTONIC_DEADLINE'])
def room(need):
 guard()
 if DEADLINE-time.monotonic()<need:raise TimeoutError('stop before exhaustion: need '+str(need))
def load_model(spec):
 base=AutoModelForCausalLM.from_pretrained(spec['base'],torch_dtype=torch.bfloat16,attn_implementation='eager',trust_remote_code=False,local_files_only=True)
 base.requires_grad_(False).to('npu:0').eval()
 if spec['checkpoint']:
  p=Path(spec['checkpoint']);assert sha(p/'adapter_model.safetensors')==spec['sha256'] and sha(p/'adapter_config.json')==spec['config_sha256']
  net=PeftModel.from_pretrained(base,str(p),local_files_only=True,is_trainable=False).eval()
  assert net.active_adapters==['default'] and not any(getattr(m,'merged',False) for m in net.modules())
  saved=load_file(str(p/'adapter_model.safetensors'));active=get_peft_model_state_dict(net)
  assert set(saved)==set(active) and len(active)==base.config.num_hidden_layers*4
  for name,v in saved.items():assert torch.equal(v,active[name].detach().cpu())
 else:
  net=base;assert not isinstance(net,PeftModel)
 assert not net.training and next(net.parameters()).dtype==torch.bfloat16 and next(net.parameters()).device==torch.device('npu:0')
 return net
def main():
 lock=read(D/'lock.json');h=sha(D/'lock.json');assert h==(D/'lock.sha256').read_text().strip() and sha(A/'protocol.lock.yaml')==PARENT
 for n,v in lock['files'].items():assert sha(D/n)==v,n
 parent=read(A/'protocol.lock.yaml')
 for n in ['scoring.py','sources/gsm_original.py','device.py']:assert sha(A/n)==parent['files'][n]
 specs=read(D/'models.json');src=read(D/'data_source.json');assert sha(src['path'])==lock['source_sha']
 # One archive is the atomic commit unit; it always contains whole historical batches.
 f=D/'svamp_predictions.jsonl.gz';committed=compressed_rows(f) if f.exists() else []
 seen={(q['instance'],q['id']) for q in committed}
 assert len(seen)==len(committed) and all(q['lock']==h and q['id'] in lock['sample_ids'] and q['instance'] in KEYS for q in committed)
 dataset={r['ID']:r for r in records(src['path'])}
 ids=lock['sample_ids'];texts=[user_text(dataset[i]['Body'],dataset[i]['Question']) for i in ids]
 assert [digest(t) for t in texts]==read(D/'sample.json')['input_sha256']
 tok=AutoTokenizer.from_pretrained(specs[KEYS[0]]['base'],local_files_only=True,trust_remote_code=False)
 assert digest(tok.chat_template)==lock['template_sha']
 prompts=[prompt_ids(tok,lock['prompt'],t) for t in texts]
 assert lock['generation']['pad_token_id']==tok.pad_token_id==151643
 torch.npu.set_device(0)
 env=dict(name=torch.npu.get_device_name(0),map=subprocess.check_output(['npu-smi','info','-m'],text=True),driver=Path('/usr/local/Ascend/driver/version.info').read_text(),cann=str(Path('/usr/local/Ascend/cann').resolve()),versions={n:md.version(n) for n in ['torch','torch_npu','transformers','peft']})
 event(D/'events.jsonl',dict(event='runtime',env=env,lock=h))
 delays=[]
 for idx,key in enumerate(KEYS):
  spec=specs[key]
  if not spec['available']:continue
  if all((key,i) in seen for i in ids):continue
  if idx in (4,7):
   cost=sum(delays)/len(delays) if delays else read(D/'preflight.json')['historical_wall_s']/10
   count=sum(specs[k]['available'] and not all((k,i) in seen for i in ids) for k in KEYS[idx:idx+3])
   needed=1.25*cost*count+45
   event(D/'events.jsonl',dict(event='seed_gate',key=key,remaining_s=DEADLINE-time.monotonic(),projected_s=needed,space=space()));room(needed)
  room(65);t=time.monotonic();net=load_model(spec);torch.npu.synchronize()
  eos=net.generation_config.eos_token_id;assert eos==lock['generation']['eos_token_id']
  event(D/'events.jsonl',dict(event='load',key=key,checkpoint=spec['checkpoint'],active_adapter=net.active_adapters if spec['checkpoint'] else None,sha256=spec['sha256'],seconds=time.monotonic()-t))
  for j in (0,96,192):
   batch=ids[j:j+96];ps=prompts[j:j+96];already=[(key,i) in seen for i in batch]
   if all(already):continue
   assert not any(already),'incomplete historical layout, investigate before restarting'
   assert max(map(len,ps))+512<=net.config.max_position_embeddings
   room(50);tick=time.monotonic()
   with torch.inference_mode():out=generate(net,ps,tok.pad_token_id,eos,512,False)
   torch.npu.synchronize();cost=time.monotonic()-tick
   new=[]
   for i,seq in zip(batch,out,strict=True):
    assert seq and len(seq)<=512 and (seq[-1] in eos or len(seq)==512)
    text=tok.decode(seq,skip_special_tokens=True);gold=gold_decimal(dataset[i]['Answer'])
    new.append(dict(instance=key,id=i,lock=h,answer=gold,text=text,token_ids=seq,n_tokens=len(seq),hit_cap=len(seq)==512,finish='eos' if seq[-1] in eos else 'length',scores=evaluate(text,gold)))
   guard();dump_compressed(f,committed+new);committed.extend(new);seen.update((key,i) for i in batch)
   event(D/'events.jsonl',dict(event='batch',key=key,offset=j,n=len(batch),seconds=cost,prompt_width=max(map(len,ps)),memory_peak_b=torch.npu.max_memory_allocated()));print(key,j,len(committed),round(cost,2),flush=True)
  del net;gc.collect();torch.npu.empty_cache();torch.npu.synchronize()
  dt=time.monotonic()-t;delays.append(dt);event(D/'events.jsonl',dict(event='complete',key=key,seconds=dt))
if __name__=='__main__':main()

