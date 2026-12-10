"""Allow-listed evaluation only. Sequence generation receives question tokens only."""
import time
t0=time.monotonic()
import sys,contextlib,gc,json,warnings,subprocess,importlib.metadata as md
from collections import Counter
import torch,torch_npu
from transformers import AutoModelForCausalLM,AutoTokenizer,GenerationConfig
from peft import PeftModel,get_peft_model_state_dict
from safetensors.torch import load_file
from opd.data import prompt_ids,through_eos,read_split
from opd.model import generate as historical_generate
from io3 import *
MODE=sys.argv[1]; end=t0+float(sys.argv[2]); assert MODE in ('probe','formal')
specs=read(D/'roster.json'); split=read(D/'splits.json'); plan=read(D/'probe_plan.json')
torch.npu.set_device(0); dev=torch.device('npu:0')
docs=read_split(CFG['dataset'],'train')
tok=AutoTokenizer.from_pretrained(CFG['student'],local_files_only=True)
teacher_tok=AutoTokenizer.from_pretrained(CFG['teacher'],local_files_only=True)
assert tok.get_vocab()==teacher_tok.get_vocab() and tok.chat_template==teacher_tok.chat_template
pad=tok.pad_token_id
def room(need):
 if time.monotonic()+need>end:raise RuntimeError(f'BUDGET: need {need:.1f} seconds')
def text_hash(x):return digest(json.dumps(x,sort_keys=True))
def ids(i):return prompt_ids(tok,CFG['prompt'],docs[i]['question'])
def pad_inputs(ps):
 w=max(map(len,ps));return [[pad]*(w-len(p))+p for p in ps],[[0]*(w-len(p))+[1]*len(p) for p in ps]
def todev(a):return torch.tensor(a,device=dev)
def sync():torch.npu.synchronize()
def clean():gc.collect();torch.npu.empty_cache()
def load(key):
 room(20); spec=specs[key];assert spec['available']
 net,info=AutoModelForCausalLM.from_pretrained(spec['base'],local_files_only=True,trust_remote_code=False,torch_dtype=torch.bfloat16,attn_implementation='eager',output_loading_info=True)
 assert not any(info[k] for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')),info
 net=net.requires_grad_(False).to(dev).eval()
 ck=spec['checkpoint']; key_count=0
 if ck:
  ck=Path(ck);cfg=read(ck/'adapter_config.json')
  assert cfg['base_model_name_or_path']==spec['base'] and cfg['r']==8 and cfg['lora_alpha']==16 and set(cfg['target_modules'])=={'q_proj','v_proj'} and ck.name=='checkpoint-125'
  assert sha(ck/'adapter_model.safetensors')==spec['weight_sha']
  saved=load_file(str(ck/'adapter_model.safetensors'))
  net=PeftModel.from_pretrained(net,str(ck),is_trainable=False,local_files_only=True).eval()
  now=get_peft_model_state_dict(net);assert set(saved)==set(now)
  assert len(now)==net.config.num_hidden_layers*4 and net.active_adapters==['default']
  for k,v in saved.items():
   assert v.shape==now[k].shape and torch.equal(v,now[k].detach().cpu()) and ('q_proj' in k or 'v_proj' in k)
   assert (v.shape[0] if 'lora_A' in k else v.shape[1])==8
  assert not any(getattr(m,'merged',False) for m in net.modules())
  key_count=len(now)
 else: assert not isinstance(net,PeftModel)
 assert not net.training and next(net.parameters()).device==dev
 append(D/'receipts/loads.jsonl',dict(instance=key,mode=MODE,base=spec['base'],checkpoint=str(ck) if ck else None,base_loader=info,adapter_missing=[],adapter_unexpected=[],verified_key_count=key_count,adapter=getattr(net,'active_adapters',None) if ck else None,dtype=str(next(net.parameters()).dtype),training=net.training))
 return net
def forward(net,i):
 x=todev([ids(i)]);m=torch.ones_like(x);p=m.cumsum(-1)-1
 v=net(input_ids=x,attention_mask=m,position_ids=p,use_cache=False).logits[0,-1].detach().float().cpu()
 assert torch.isfinite(v).all()
 return v
def compare(a,b):
 av,ai=a.topk(5);bv,bi=b.topk(5);diff=(a-b).abs()
 return dict(max_abs=diff.max().item(),mean_abs=diff.mean().item(),top5_overlap=len(set(ai.tolist())&set(bi.tolist()))/5,top1_a=ai[0].item(),top1_b=bi[0].item(),margin_a=(av[0]-av[1]).item(),margin_b=(bv[0]-bv[1]).item(),sha_a=hashlib.sha256(a.numpy().tobytes()).hexdigest(),sha_b=hashlib.sha256(b.numpy().tobytes()).hexdigest())
def generation(net,group,probe=False):
 room(45);ps=[ids(i) for i in group];X,M=pad_inputs(ps);width=len(X[0])
 assert width+512<=net.config.max_position_embeddings
 eos=net.generation_config.eos_token_id
 g=GenerationConfig(max_new_tokens=512,do_sample=False,temperature=1.,top_p=1.,top_k=50,repetition_penalty=1.,eos_token_id=eos,pad_token_id=pad,use_cache=True)
 assert not g.stop_strings and all(t in tok.all_special_ids for t in eos)
 if probe:
  log=D/'receipts/development-attempts.jsonl'
  used=sum(v['count'] for v in rows(log)) if log.exists() else 0
  assert used+len(group)<=128 and set(group)<=set(split['development'])
  append(log,dict(count=len(group),ids=group,kind='scored_generate'))
 positions=[]
 def hook(mod,args,kwargs):
  if not positions:
   pos=kwargs.get('position_ids');positions.append(None if pos is None else pos.cpu().tolist())
 actual=net.get_base_model() if isinstance(net,PeftModel) else net
 handle=actual.register_forward_pre_hook(hook,with_kwargs=True) if probe else None
 started=time.monotonic()
 try:
  output=net.generate(input_ids=todev(X),attention_mask=todev(M),generation_config=g,return_dict_in_generate=probe,output_scores=probe)
 finally:
  if handle: handle.remove()
 seq=output.sequences if probe else output
 assert seq[:,:width].tolist()==X
 result=[];sync();sec=time.monotonic()-started
 for j,(i,tokens) in enumerate(zip(group,seq[:,width:].tolist(),strict=True)):
  valid=through_eos(tokens,eos);has_eos=valid[-1] in eos;assert has_eos or len(valid)==512
  if probe:
   assert positions[0] is not None and [v for v,live in zip(positions[0][j],M[j]) if live]==list(range(len(ps[j])))
  msg=[{'role':'system','content':CFG['prompt']},{'role':'user','content':docs[i]['question']}]
  rendered=tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
  assert tok.encode(rendered,add_special_tokens=False)==ps[j] and ps[j]==prompt_ids(teacher_tok,CFG['prompt'],docs[i]['question'])
  assert rendered.endswith('<|im_start|>assistant\n') and rendered.count('<|im_start|>')==3
  entry=dict(row=i,question=docs[i]['question'],input_ids=ps[j],input_width=width,left_pad=width-len(ps[j]),token_ids=valid,raw=tok.decode(valid,skip_special_tokens=True),raw_with_special=tok.decode(valid,skip_special_tokens=False),length=len(valid),hit_cap=len(valid)==512,stopped_on_eos=has_eos,finish_reason='eos' if has_eos else 'length',batch_seconds=sec,amortized_seconds=sec/len(group))
  if probe:entry.update(messages=msg,rendered=rendered,padded_input=X[j],mask=M[j],positions=positions[0][j],generation_config=g.to_dict(),suffix_including_batch_pad=tokens)
  result.append(entry)
 return result,([s.float().cpu() for s in output.scores] if probe else [])
def probes():
 env=dict(device=torch.npu.get_device_name(0),device_map=subprocess.check_output(['npu-smi','info','-m'],text=True),driver=Path('/usr/local/Ascend/driver/version.info').read_text(),cann=str(Path('/usr/local/Ascend/cann').resolve()),packages={k:md.version(k) for k in ['torch','torch_npu','peft','transformers','safetensors']})
 dump(D/'receipts/environment.json',env)
 good={};base={};loadrows=[];first=split['development'][:2]
 for key,s in specs.items():
  if not s['available']:continue
  net=load(key);active=[forward(net,i) for i in first];repeat=[forward(net,i) for i in first]
  if not s['checkpoint']:base[s['base']]=active
  off=[]
  if s['checkpoint']:
   with net.disable_adapter():off=[forward(net,i) for i in first]
  del net;clean();net=load(key);reload=[forward(net,i) for i in first]
  for j,i in enumerate(first):
   row=dict(instance=key,row=i,input_ids=ids(i),position=len(ids(i))-1,repeat=compare(active[j],repeat[j]),reload=compare(active[j],reload[j]),active_vs_clean=compare(active[j],base[s['base']][j]))
   if off:row['disabled_vs_clean']=compare(off[j],base[s['base']][j])
   append(D/'numerics.jsonl',row)
   assert row['repeat']['max_abs']==row['reload']['max_abs']==0
   if off:assert row['disabled_vs_clean']['max_abs']==0 and row['active_vs_clean']['max_abs']>0
  loadrows.append(dict(instance=key,base=s['base'],checkpoint=s['checkpoint'],sha=s['weight_sha'],seed=int(key.split('-')[1]),step=125 if off else None,rank=8 if off else None,alpha=16 if off else None,targets='q_proj,v_proj' if off else None,activated='default' if off else None,missing=0,unexpected=0,reload_max=0,repeat_max=0,passed=True))
  table(D/'load_checks.csv',loadrows)
  if key in ('E0-42','E1-42'):
   devs=split['development'][:6];short=min(devs,key=lambda i:len(ids(i)));long=max(devs,key=lambda i:len(ids(i)))
   mixed,scores=generation(net,[short,long],True)
   for j,i in enumerate([short,long]):
    single,ss=generation(net,[i],True)
    aa=mixed[j]['token_ids'];bb=single[0]['token_ids']
    mismatch=next((k for k,(a,b) in enumerate(zip(aa,bb)) if a!=b),None)
    diag=None
    if mismatch is not None:
     v,u=scores[mismatch][j],ss[mismatch][0];diag=compare(v,u)
     diag['winner_ranks']=[int((u>u[aa[mismatch]]).sum())+1,int((v>v[bb[mismatch]]).sum())+1]
     diag['explained']=max(diag['winner_ranks'])<=2 and max(diag['margin_a'],diag['margin_b'])<=2*diag['max_abs']+1e-12
    append(D/'receipts/batch_probe.jsonl',dict(instance=key,row=i,at=mismatch,paired=diag,same=aa==bb))
    for tag,x in [('single',single[0]),('mixed',mixed[j])]:append(D/'rows/development.jsonl',dict(instance=key,layout=tag,**x))
    assert aa==bb or (diag and diag['explained']), 'Unexplained batch divergence'
    del ss
   del scores
   # Direct check against the archived generation helper under the same mixed shape.
   log=D/'receipts/development-attempts.jsonl';assert sum(x['count'] for x in rows(log))+2<=128
   append(log,dict(count=2,ids=[short,long],kind='archived_helper'))
   old=historical_generate(net,[ids(short),ids(long)],pad,net.generation_config.eos_token_id,512,False)
   assert old==[r['token_ids'] for r in mixed]
  del net;clean();good[key]=True
 dump(D/'receipts/probes_passed.json',good)
def formal():
 lock=read(D/'protocol.lock.yaml');h=sha(D/'protocol.lock.yaml');assert h==(D/'protocol.lock.sha256').read_text().strip()
 for file,expected in lock['files'].items():assert sha(D/file)==expected
 permitted=read(D/'receipts/probes_passed.json');assert set(permitted)==set(lock['instances'])
 from scoring import score
 estimates=[]
 for key in lock['instances']:
  dest=D/'rows'/f'{key}.jsonl';prev=rows(dest) if dest.exists() else []
  have={r['row'] for r in prev};assert len(have)==len(prev) and all(r['protocol_sha']==h for r in prev)
  if len(have)==200:continue
  assert permitted[key];room(90);net=load(key)
  for start in range(0,200,96):
   original=split['validation'][start:start+96];group=[i for i in original if i not in have]
   if not group:continue
   result,_=generation(net,group);batch_s=result[0]['batch_seconds']
   estimates.append(batch_s)
   for entry in result:
    i=entry['row'];gold=docs[i]['answer']
    append(dest,dict(instance=key,seed=int(key.split('-')[1]),protocol_sha=h,gold_raw=gold,scores=score(entry['raw'],gold),**entry))
   print(key,start,len(group),round(batch_s,2),flush=True)
   if key==lock['instances'][0] and start==0:
    forecast=batch_s*3*len(lock['instances'])+20*len(lock['instances'])+180
    dump(D/'receipts/first_batch_budget.json',dict(first_batch_s=batch_s,projected_remaining_s=forecast,remaining_s=end-time.monotonic()))
    room(forecast)
  assert [x['row'] for x in rows(dest)]==split['validation'];del net;clean()
if __name__=='__main__':
 with torch.inference_mode():
  if MODE=='probe':probes()
  else:formal()
