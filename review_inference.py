"""Replay a published 200-question development/seen run on one authorized Ascend device."""
import argparse,csv,gzip,hashlib,json,sys
from decimal import Decimal
from pathlib import Path
from check_adapter import ROOT,digest,inspect
sys.path.insert(0,str(ROOT/'project_sources'))
sys.path.insert(0,str(ROOT/'scorers'))
from gsm_original_core import is_correct,extract_answer
from scoring import explicit,numeric

def read_rows(p):
    with gzip.open(p,'rt') as f:
        for line in f:yield json.loads(line)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',choices=['gsm8k-dev','svamp-seen'],required=True)
    ap.add_argument('--instance',required=True);ap.add_argument('--base',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    order=json.loads((ROOT/'inputs/order.json').read_text())['GSM8K_dev' if args.dataset=='gsm8k-dev' else 'SVAMP_seen']
    lock=json.loads(next((ROOT/'project_sources/phase3a').glob('*/protocol.lock.yaml')).read_bytes())
    with (ROOT/'models.csv').open() as f:models={r['instance']:r for r in csv.DictReader(f)}
    k=args.instance
    base_key='teacher' if k=='E1-0-42' else 'student'
    if k not in models and k not in ('E0-0-42','E1-0-42'):ap.error('unknown model instance')
    assert digest(args.base/'model.safetensors')==models[base_key]['weights_sha256']
    if args.dataset=='gsm8k-dev':
        bag={q['id']:(q['question'],q['gold_raw'],q) for q in read_rows(ROOT/'predictions/gsm8k_dev.jsonl.gz') if q['instance']==k}
    else:
        data={x['ID']:x for x in json.loads((ROOT/'inputs/SVAMP.json').read_text(),parse_float=Decimal,parse_int=Decimal)}
        bag={}
        for q in read_rows(ROOT/'predictions/svamp.jsonl.gz'):
            if q['split']=='seen' and q['instance']==k:
                r=data[q['id']]; bag[q['id']]=(r['Body'].strip()+'\n'+r['Question'].strip(),'#### '+q['answer'],q)
    if list(bag)!=order:ap.error('this dataset has no complete archived prediction set for the selected instance')
    if len(order)!=200:raise ValueError('expected 200 ordered IDs')
    if args.out.exists():ap.error('choose a new output path')
    import torch,torch_npu
    from peft import PeftModel
    from opd.model import model,tokenizer,generate
    from opd.data import prompt_ids
    tok=tokenizer(str(args.base));assert hashlib.sha256(tok.chat_template.encode()).hexdigest()==lock['template_sha']
    torch.npu.set_device(0)
    net=model(str(args.base),'npu:0',{'attention':'eager'})
    if k not in ('E0-0-42','E1-0-42'):
        ck=inspect(models[k]);net=PeftModel.from_pretrained(net,str(ck),is_trainable=False,local_files_only=True).eval()
        assert net.active_adapters==['default']
    eos=net.generation_config.eos_token_id;assert eos==lock['generation']['eos_token_id']
    sums=dict(n=0,token_identical=0,gsm_original=0,explicit=0)
    with args.out.open('x') as out,torch.inference_mode():
        for start in (0,96,192):
            group=order[start:start+96]
            prompts=[prompt_ids(tok,lock['prompt'],bag[i][0]) for i in group]
            seqs=generate(net,prompts,tok.pad_token_id,eos,512,False);torch.npu.synchronize()
            for i,seq in zip(group,seqs,strict=True):
                text=tok.decode(seq,skip_special_tokens=True);_,gold,prior=bag[i];v=explicit(text)['value']
                flags=dict(token_identical=seq==prior['token_ids'],gsm_original=is_correct(text,{'answer':gold}),explicit=v is not None and v==numeric(extract_answer(gold)))
                for key in flags:sums[key]+=int(flags[key])
                sums['n']+=1
                out.write(json.dumps(dict(id=i,instance=k,text=text,token_ids=seq,**flags),ensure_ascii=False)+'\n')
    print(json.dumps(sums))
if __name__=='__main__':main()

