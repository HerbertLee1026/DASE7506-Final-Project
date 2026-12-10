"""Run the registered E5/E6 experiment using Phase 2's original train loop."""
from shared import *
import argparse,contextlib,gc,math,shutil,sys,traceback
import torch,torch_npu
from peft import PeftModel
from opd.data import prompt_ids
from opd.model import generate
from opd.experiment import monitor
from phase2 import engine as eng

def execute(method,seed,f):
 cfg=read(D/'config.json');c=cfg['base_config'];split=read(D/'split.json');order=split['order'][str(seed)];val=split['validation']
 hist=read(D/'historical_models.json');key=f'{method}-{seed}';initial=hist[key]['initial_adapter']
 lock=read(A/'protocol.lock.yaml');assert sha(A/'protocol.lock.yaml')==LOCK
 assert read(D/'probe/passed.json')['rows']==400
 active=read(f/'effective.json');assert active['config_sha']==sha(D/'config.json') and active['order']==order
 assert all(sha(D/n)==h for n,h in active['source_sha'].items())
 torch.npu.set_device(0);assert torch.npu.get_device_name(0)=='Ascend910_9382'
 sel=docs(c['dataset'],split['train']+val)
 def training_docs(root,split_name):
  assert root==c['dataset'] and split_name=='train';return sel
 eng.read_split=training_docs
 assert eng.PLAN['rollout_max']==96 and eng.PLAN['batch']==8
 eng.PLAN={**eng.PLAN,'rollout_max':384}
 orig_model,orig_stage,orig_draw,orig_pack,orig_align,orig_loss=eng.assets_model,eng.stage,eng.draw,eng.pack,eng.aligned,eng.objective
 state=dict(version=0,draws=0,batches=0,aligned=0,updated=initial)
 def load(role,lora=False):
  net=orig_model(role,lora)
  if role=='student' and 'student' not in state:
   assert lora and eng.state_digest(net)==initial;state['student']=net
  if role=='teacher':
   assert all(not p.requires_grad for p in net.parameters());state['teacher_frozen']=True
  assert not net.training and next(net.parameters()).device.type=='npu';return net
 eng.assets_model=load
 @contextlib.contextmanager
 def stage(folder,name,step):
  if name=='optimizer' and step==1 and method=='E5':
   src=list(rows(f/'contexts.jsonl'));assert len(src)==125 and all(x['version']==0 for x in src)
   dump(f/'fixed_receipt.json',dict(context_sha=sha(f/'contexts.jsonl'),generation_completed_before_update=1,count=sum(len(b['rows']) for b in src),policy_sha=initial,time=now()))
  if name=='optimizer':before=eng.state_digest(state['student'])
  with orig_stage(folder,name,step):yield
  if name=='optimizer':
   after=eng.state_digest(state['student']);assert before==state['updated'] and after!=before and step==state['version']+1
   state.update(version=step,updated=after)
   put(f/'policy_updates.jsonl',dict(step=step,before=before,after=after))
   if step==1:
    assert state.get('grad_ok');dump(f/'first_step_passed.json',dict(gradient_verified=True,updates=1,after=after,before=before))
   if step%25==0:assert shutil.disk_usage(f).free>35*2**30
 eng.stage=stage
 archive=Path(hist[key]['run'])/'contexts.jsonl'
 historical_batches=list(rows(archive))
 assert len(historical_batches)==125
 def draw(net,ps,tok,which,j):
  assert net is state['student'] and which==seed and j==state['draws']
  ver=state['version'];sig=eng.state_digest(net)
  assert ver==(0 if method=='E5' else j) and sig==(initial if method=='E5' else state['updated'])
  rs=orig_draw(net,ps,tok,which,j);assert len(rs)==len(ps)==8 and all(0<len(x)<=384 and (len(x)==384 or x[-1] in lock['generation']['eos_token_id']) and not set(x[:-1]).intersection(lock['generation']['eos_token_id']) for x in rs)
  if ver==0:
   old=historical_batches[j]
   assert old['rows']==order[j*8:j*8+8]
   matches=[seq[:96]==arch for seq,arch in zip(rs,old['tokens'],strict=True)]
   put(f/'prefix_replay.jsonl',dict(step=j+1,rows=old['rows'],matched=matches,reference=str(archive),compared='unchanged initial policy; per-batch historical RNG'))
  put(f/'generation_policies.jsonl',dict(step=j+1,version=ver,policy_sha=sig,rows=order[j*8:j*8+8],time=now(),max_new_tokens=384));state['draws']+=1
  return rs
 eng.draw=draw
 def pack(ps,rs,pad,dev):
  out=orig_pack(ps,rs,pad,dev);ids,attn,valid=out
  assert ids.shape[1]<=state['student'].config.max_position_embeddings
  state['batches']+=1
  if state['batches']==1:
   a,b,v=[x.cpu().tolist() for x in out];mapping=[];absolute=[];k=0
   for row,(prompt,tokens) in enumerate(zip(ps,rs,strict=True)):
    n=len(prompt);m=len(tokens);rest=len(a[row])-n-m
    assert a[row]==prompt+tokens+[pad]*rest and b[row]==[1]*(n+m)+[0]*rest and v[row]==[False]*n+[True]*m+[False]*rest
    for j in range(m):
     assert a[row][n+j]==tokens[j] and v[row][n+j]
     mapping.append(j>=96)
     if j==96:absolute.append((k,row,n+j-1))
     k+=1
   assert any(mapping);state['suffix']=mapping;state['absolute']=absolute
   assert ids[:,1:][valid[:,1:]].tolist()==[t for s in rs for t in s]
   dump(f/'first_alignment.json',dict(prompts=list(map(len,ps)),lengths=list(map(len,rs)),width=ids.shape[1],effective_tokens=len(mapping),tokens_from_97=sum(mapping),predictor_positions_97=absolute,prompt_padding_ignored=True,eos_inclusive=True))
  return out
 eng.pack=pack
 def aligned(logits,valid):
  out=orig_align(logits,valid)
  if state['batches']==1:
   for k,row,pos in state['absolute']:assert torch.equal(out[k].detach(),logits[row,pos].detach())
   state['aligned']+=1
  return out
 eng.aligned=aligned
 def objective(s,t,labels,kind):
  assert kind=='reverse_kl' and s.requires_grad and not t.requires_grad and t.grad_fn is None
  result=orig_loss(s,t,labels,kind)
  if state['batches']==1:
   assert state['aligned']==2 and s.shape[0]==len(state['suffix'])
   mask=torch.tensor(state['suffix'],device=s.device)
   with torch.no_grad():
    a=b=0.
    for i in range(0,s.shape[0],64):
     sl=s[i:i+64].detach().float().log_softmax(-1);tl=t[i:i+64].float().log_softmax(-1)
     per=(sl.exp()*(sl-tl)).sum(-1);m=mask[i:i+64];x=(per*m).sum().item()
     b+=x;a+=per.sum().item()-x
    err=abs((a+b)/len(mask)-result[0].item());assert err<2e-5 and b>0
   dump(f/'first_loss.json',dict(total=len(mask),suffix_tokens=sum(state['suffix']),prefix_KL_sum=a,suffix_KL_sum=b,original_token_mean=result[0].item(),abs_difference=err,dtype=str(result[0].dtype)))
   def check_grad(g):
    inds=[p[0] for p in state['absolute']];values=g[inds].float().abs().sum(-1).tolist()
    assert all(math.isfinite(x) and x>0 for x in values)
    state['grad_ok']=True;dump(f/'first_gradient.json',dict(flat_offsets=inds,token97_gradient_L1=values))
   s.register_hook(check_grad)
  return result
 eng.objective=objective
 def grade(net,tok,docs_used,ids,folder,limit,batch):
  assert ids==val and limit==512 and batch==96 and state['version']==125
  assert state['draws']==state['batches']==125 and state['teacher_frozen']
  if method=='E5':assert read(f/'fixed_receipt.json')['context_sha']==sha(f/'contexts.jsonl')
  ref=list(rows(A/'rows/E0-42.jsonl'))
  def evaluate(model,path,expected=None):
   allrows=[]
   with torch.inference_mode():
    for j in [0,96,192]:
     g=val[j:j+96];ps=[prompt_ids(tok,c['prompt'],sel[i]['question']) for i in g]
     assert all(p==r['input_ids'] or p==r['input_ids'][r['left_pad']:] for p,r in zip(ps,ref[j:j+len(g)],strict=True))
     assert tok.pad_token_id==151643 and model.generation_config.eos_token_id==lock['generation']['eos_token_id']
     width=max(map(len,ps));assert width+512<=model.config.max_position_embeddings
     start=time.monotonic();outs=generate(model,ps,tok.pad_token_id,model.generation_config.eos_token_id,512,False);torch.npu.synchronize();dt=time.monotonic()-start
     for off,(i,p,seq) in enumerate(zip(g,ps,outs,strict=True)):
      text=tok.decode(seq,skip_special_tokens=True);sc=marks(text,sel[i]['answer'])
      if expected is not None:assert expected[j+off]['token_ids']==seq
      q=dict(row=i,question=sel[i]['question'],input_ids=p,input_width=width,left_pad=width-len(p),token_ids=seq,raw=text,gold_raw=sel[i]['answer'],answer=sc['historical']['value'],gold=sc['historical']['reference'],correct=sc['historical']['correct'],scores=sc,length=len(seq),hit_cap=len(seq)==512,stopped_on_eos=seq[-1] in model.generation_config.eos_token_id,protocol_sha=LOCK,config_sha=active['config_sha'],instance=key,seed=seed,amortized_s=dt/len(g))
      if path:put(path,q)
      allrows.append(q)
   return allrows
  with orig_stage(f,'evaluation_live',125):live=evaluate(net,None)
  with orig_stage(f,'reload_eval_load',125):
   fresh=PeftModel.from_pretrained(orig_model('student'),str(f/'checkpoint-125'),is_trainable=False,local_files_only=True).eval()
   assert fresh.active_adapters==['default'] and not any(getattr(m,'merged',False) for m in fresh.modules())
  with orig_stage(f,'evaluation',125):actual=evaluate(fresh,f/'predictions.jsonl',live)
  dump(f/'reload_outputs.json',dict(verified_token_identical=len(actual),batches=[96,96,8],weight_sha=sha(f/'checkpoint-125/adapter_model.safetensors'),prediction_sha=sha(f/'predictions.jsonl')))
  return dict(n=len(actual),correct=sum(q['correct'] for q in actual),parsed=sum(q['answer'] is not None for q in actual))
 eng.grade=grade
 with monitor(f):eng.train(f,method,seed,order,val,False,None)
 r=read(f/'result.json');assert r['reload_delta']==0 and r['steps']==125 and r['initial_adapter']==initial
 return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('method',choices=['E5','E6']);p.add_argument('seed',type=int,choices=[42,123,2026]);p.add_argument('directory',type=Path);a=p.parse_args()
 execute(a.method,a.seed,a.directory.resolve())

