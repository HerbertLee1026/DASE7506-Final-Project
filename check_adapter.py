"""Verify a published PEFT adapter, or load it together with the specified local student."""
import argparse
import csv
import hashlib
import json
import struct
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def inspect(row):
    ck=ROOT/row['adapter_dir']
    weight=ck/'adapter_model.safetensors';cfg=ck/'adapter_config.json'
    assert digest(weight)==row['weights_sha256'] and digest(cfg)==row['config_sha256']
    conf=json.loads(cfg.read_bytes())
    assert conf['base_model_name_or_path']==row['base_model']
    assert conf['r']==8 and conf['lora_alpha']==16 and set(conf['target_modules'])=={'q_proj','v_proj'}
    with weight.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(n))
    keys=[k for k in header if k!='__metadata__']
    assert len(keys)==96 and all(k.endswith(('.lora_A.weight','.lora_B.weight')) for k in keys)
    for k in keys:
        assert len(header[k]['shape'])==2 and 8 in header[k]['shape']
    print(row['instance'], 'step='+row['step'], f'{len(keys)} LoRA tensors',row['weights_sha256'])
    return ck

def load_local(row,basepath,ck):
    import torch
    from transformers import AutoModelForCausalLM
    from peft import PeftModel,get_peft_model_state_dict
    from safetensors.torch import load_file
    with (ROOT/'models.csv').open() as f: base=next(r for r in csv.DictReader(f) if r['instance']=='student')
    assert digest(basepath/'model.safetensors')==base['weights_sha256'], 'student base SHA-256 mismatch'
    net=AutoModelForCausalLM.from_pretrained(str(basepath),local_files_only=True,trust_remote_code=False,torch_dtype=torch.bfloat16,attn_implementation='eager').eval()
    adapted=PeftModel.from_pretrained(net,str(ck),is_trainable=False,local_files_only=True).eval()
    assert adapted.active_adapters==['default']
    saved=load_file(str(ck/'adapter_model.safetensors'));actual=get_peft_model_state_dict(adapted)
    assert actual.keys()==saved.keys() and all(torch.equal(v.cpu(),actual[k].detach().cpu()) for k,v in saved.items())
    print('Loaded the original student on CPU; all active adapter tensors match the archive.')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--instance',help='e.g. E6-384-42; omitted checks all 21 weight files')
    ap.add_argument('--base',type=Path,help='local Qwen2.5-0.5B-Instruct directory; also performs a CPU load check')
    args=ap.parse_args()
    if args.base and not args.instance:ap.error('--base requires a single --instance')
    with (ROOT/'models.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['adapter_dir'] and (not args.instance or r['instance']==args.instance)]
    if not rows:ap.error('unknown adapter instance')
    for r in rows:
        ck=inspect(r)
        if args.base:load_local(r,args.base,ck)

