"""One serial evaluation. Commit each full fixed-layout batch once."""
import gc,time,sys,os,subprocess
from common_ext import *
import torch,torch_npu
from transformers import AutoTokenizer
from worker import load_model
from grading import evaluate
from data4 import records
from opd.model import generate
from opd.data import prompt_ids

def main():
    lk,h=locked(); models=read(D/'models.json'); sample=read(D/'sample.json')
    raw={r['ID']:r for r in records(O/'SVAMP.json')}; base=models[MODELS[0]]['base']
    assert sha(Path(base)/'model.safetensors')==models[MODELS[0]]['sha256']
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    assert digest(tokenizer.chat_template)==lk['template_sha'] and tokenizer.pad_token_id==151643
    prompts={}
    for split,s in sample.items():
        for i,d in zip(s['ids'],s['input_sha256'],strict=True):
            msg=user_text(raw[i]['Body'],raw[i]['Question']);assert digest(msg)==d
            prompts[i]=prompt_ids(tokenizer,lk['prompt'],msg)
    deadline=float(os.environ['P4_MONOTONIC_DEADLINE'])
    reserve=lambda seconds: time.monotonic()+seconds<deadline
    torch.npu.set_device(0);env=dict(device=str(torch.npu.get_device_name(0)),logical=0,physical=subprocess.check_output(['npu-smi','info','-m'],text=True),torch=str(torch.__version__),torch_npu=str(torch_npu.__version__),CANN=str(Path('/usr/local/Ascend/cann').resolve()))
    event(D/'events.jsonl',dict(event='runtime',env=env,lock=h))
    for split,key in lk['task_order']:
        ids=sample[split]['ids']; net=None;start=time.monotonic()
        for offset in (0,96,192):
            full=task_path(split,key,offset);batch=ids[offset:offset+96]
            intent=full.with_suffix('.intent')
            if full.exists():
                complete=compressed_rows(full)
                assert [q['id'] for q in complete]==batch and all((q['split'],q['instance'],q['lock'])==(split,key,h) for q in complete)
                continue
            if intent.exists():raise RuntimeError('unconfirmed prior generation; no repeat: '+str(intent))
            guard()
            if not reserve(55):raise TimeoutError('1800s device budget')
            if net is None:
                torch.npu.reset_peak_memory_stats(); tick=time.monotonic()
                net=load_model(models[key]);torch.npu.synchronize()
                eos=net.generation_config.eos_token_id
                assert eos==lk['generation']['eos_token_id'] and not lk['generation']['do_sample']
                event(D/'events.jsonl',dict(event='load',split=split,key=key,seconds=time.monotonic()-tick,adapter=net.active_adapters if models[key]['checkpoint'] else None,sha256=models[key]['sha256']))
            ps=[prompts[i] for i in batch];width=max(map(len,ps));assert width+512<=net.config.max_position_embeddings
            with intent.open('x') as f:f.write(h)
            tick=time.monotonic()
            with torch.inference_mode():seqs=generate(net,ps,tokenizer.pad_token_id,eos,512,False)
            torch.npu.synchronize();dt=time.monotonic()-tick
            batch_records=[]
            for i,seq in zip(batch,seqs,strict=True):
                assert seq and len(seq)<=512 and (len(seq)==512 or seq[-1] in eos) and not set(seq[:-1]).intersection(eos)
                text=tokenizer.decode(seq,skip_special_tokens=True);gold=gold_decimal(raw[i]['Answer'])
                batch_records.append(dict(split=split,instance=key,seed=int(key.split('-')[-1]),id=i,lock=h,weight_sha=models[key]['sha256'],answer=gold,text=text,token_ids=seq,n_tokens=len(seq),hit_cap=len(seq)==512,finish='eos' if seq[-1] in eos else 'length',scores=evaluate(text,gold),source='new_generation'))
            dump_compressed(full,batch_records)
            event(D/'events.jsonl',dict(event='batch',split=split,key=key,offset=offset,n=len(batch),seconds=dt,input_width=width,peak_allocated_bytes=torch.npu.max_memory_allocated(),batch_file_sha256=sha(full)))
            print(split,key,offset,len(batch),round(dt,2),flush=True)
        if net is not None:
            del net;gc.collect();torch.npu.empty_cache();torch.npu.synchronize()
            event(D/'events.jsonl',dict(event='complete',split=split,key=key,seconds=time.monotonic()-start))
if __name__=='__main__':main()

