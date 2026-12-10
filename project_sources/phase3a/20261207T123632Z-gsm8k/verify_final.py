"""Offline verification of the frozen artifacts and full generated evidence."""
from collections import Counter
from io3 import *
from scoring import score
from opd.data import read_split,prompt_ids
from transformers import AutoTokenizer
def main():
 lock=read(D/'protocol.lock.yaml');h=sha(D/'protocol.lock.yaml');assert h==(D/'protocol.lock.sha256').read_text().strip()
 for n,x in lock['files'].items():assert sha(D/n)==x,n
 idx=csvs(D/'inventory.csv')
 for item in idx:
  if item['status']=='ok':assert sha(item['path'])==item['sha256'],item['path']
 cfg=read(D/'roster.json');val=lock['validation_ids'];tok=AutoTokenizer.from_pretrained(CFG['student'],local_files_only=True)
 train=read_split(CFG['dataset'],'train')
 n=0;both=0;maxwidth=0
 for key in cfg:
  p=D/'rows'/f'{key}.jsonl';rs=rows(p) if p.exists() else []
  assert len(rs)==len(set(x['row'] for x in rs))
  for x in rs:
   i=x['row'];assert x['protocol_sha']==h and i in val and x['instance']==key
   assert x['input_ids']==prompt_ids(tok,CFG['prompt'],train[i]['question']) and x['input_width']==len(x['input_ids'])+x['left_pad']
   assert x['raw']==tok.decode(x['token_ids'],skip_special_tokens=True) and x['raw_with_special']==tok.decode(x['token_ids'],skip_special_tokens=False)
   assert x['length']==len(x['token_ids'])<=512 and x['gold_raw']==train[i]['answer']
   assert x['scores']==score(x['raw'],x['gold_raw'])
   assert x['hit_cap']==(x['length']==512) and x['stopped_on_eos']==(x['token_ids'][-1] in lock['generation']['eos_token_id'])
   both+=int(x['hit_cap'] and x['stopped_on_eos']);maxwidth=max(maxwidth,x['input_width']);n+=1
  if len(rs)==200:assert [q['row'] for q in rs]==val
 sm=csvs(D/'summary.csv');ac=read(D/'receipts/analysis_counts.json')
 assert sum(int(r['n']) for r in sm if r['source']=='new_validation' and r['column']=='gsm_original')==n==ac['new']
 hist=rows(D/'rescores.jsonl');assert sum(1 for _ in hist)==ac['history']
 blind=rows(D/'blind_review.jsonl');assert len({x['blind_id'] for x in blind})==len(blind)<=60
 assert all(set(x)=={'blind_id','question','response'} for x in blind)
 for r in ['reviewer_A','reviewer_B','adjudication']:assert all(not any(v for k,v in x.items() if k!='blind_id') for x in csvs(D/'review'/f'{r}.csv'))
 attempts=rows(D/'receipts/development-attempts.jsonl');spent=sum(x['elapsed_s'] for x in rows(D/'receipts/budget.jsonl') if x['event']=='end')
 assert spent<7200 and sum(x['count'] for x in attempts)<=128
 dump(D/'receipts/final_verify.json',dict(old_rows=ac['history'],new_rows=n,formal_eos_and_cap=both,old_eos_and_cap=sum(x['hit_cap'] and x['stopped_on_eos'] for x in hist),max_padded_input_width=maxwidth,pinned_files_checked=sum(q['status']=='ok' for q in idx),verified_lock=h,human_entries=0,blind_count=len(blind),device_wall_s=spent,test_rescored_rows=0,holdout_generated_rows=0,development_generated=sum(x['count'] for x in attempts),development_ids=sorted({i for x in attempts for i in x['ids']})))
if __name__=='__main__':main()
