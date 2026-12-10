from collections import Counter,defaultdict
from decimal import Decimal
import inspect,random,unicodedata,itertools
from transformers import AutoTokenizer
from opd.data import read_split,prompt_ids
from common4 import *
from data4 import records
from grading import evaluate
from scoring import explicit,_gsm
def normalize(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def main():
 assert not (D/'lock.sha256').exists()
 budget=read(D/'preflight.json');assert budget['estimate_s']<budget['limit_s'];guard()
 parent=read(A/'protocol.lock.yaml');assert sha(A/'protocol.lock.yaml')==PARENT and list(inspect.signature(explicit).parameters)==['text'] and len(inspect.signature(_gsm.extract_answer).parameters)==1
 cases=[('#### 18','18.0','18',True,'18',True),('#### 18.0','18','18.0',False,'18',True),('#### 0.5','0.50','0.5',True,'1/2',True),('#### -2.75','-2.750','-2.75',True,'-11/4',True),(r'Result: \boxed{27}.','27',None,False,'27',True),('Stage 2 involved 11 crates.','11',None,False,None,False),('#### 9\n#### 13','9','9',True,None,False),('','0',None,False,None,False),('#### 0','-0.00','0',True,'0',True)]
 test=[]
 for text,raw,gv,gc,ev,ec in cases:
  actual=evaluate(text,Decimal(raw))
  assert (actual['gsm_original']['value'],actual['gsm_original']['correct'],actual['explicit']['value'],actual['explicit']['correct'])==(gv,gc,ev,ec)
  test.append(dict(completion=text,raw_gold=raw,adapted='#### '+gold_decimal(Decimal(raw)),expected=[gv,gc,ev,ec],actual=actual))
 dump(D/'scorer_tests.json',test)
 cfg=read(P/'configs/phase1.json');tok=AutoTokenizer.from_pretrained(cfg['student'],local_files_only=True)
 assert digest(tok.chat_template)==parent['template_sha']
 synthetic=dict(ID='CANARY_ID_849',Body='A crate holds four orange tiles.',Question='How many orange tiles are in the crate?',Equation='CANARY_EQUATION_219',Type='CANARY_TYPE_373',Answer='874611')
 msg=user_text(synthetic['Body'],synthetic['Question']);chat=[dict(role='system',content=cfg['prompt']),dict(role='user',content=msg)]
 rendered=tok.apply_chat_template(chat,tokenize=False,add_generation_prompt=True);ids=prompt_ids(tok,cfg['prompt'],msg)
 assert all(synthetic[k] not in rendered for k in ('ID','Equation','Type','Answer')) and ids==tok.encode(rendered,add_special_tokens=False) and cfg['prompt']==parent['prompt'] and rendered.endswith('<|im_start|>assistant\n')
 dump(D/'input_test.json',dict(input=synthetic,actual_messages=chat,actual_rendered=rendered,input_ids=ids))
 src=read(D/'data_source.json');assert sha(src['path'])==src['sha256']
 data=records(src['path']);ids=read(A/'splits.json')['train_excluded'];assert len(set(ids))==1000
 # Reading only the training split is sufficient. The official test and sealed evaluation are unused.
 train=read_split(cfg['dataset'],'train');train_questions={normalize(train[i]['question']) for i in ids}
 groups=defaultdict(list);exc=[];bodies=defaultdict(set)
 for row in data:
  if any(not isinstance(row[k],str) or not row[k].strip() for k in ('Body','Question')):
   exc.append(dict(id=row['ID'],reason='invalid_input'));continue
  try:gold=gold_decimal(row['Answer'])
  except (ValueError,ArithmeticError):
   exc.append(dict(id=row['ID'],reason='invalid_gold'));continue
  key=normalize(user_text(row['Body'],row['Question']));groups[key].append((row['ID'],gold));bodies[normalize(row['Body'])].add(normalize(row['Question']))
 retained=[]
 for key,g in groups.items():
  g.sort()
  if len({v for _,v in g})>1:exc.extend(dict(id=i,reason='conflicting_gold_same_full_text') for i,_ in g);continue
  exc.extend(dict(id=i,reason='duplicate_full_text',keeper=g[0][0]) for i,_ in g[1:])
  if key in train_questions:exc.append(dict(id=g[0][0],reason='GSM8K_train_exact_overlap'))
  else:retained.append(g[0][0])
 sample=random.Random(42).sample(sorted(retained),200);by_id={r['ID']:r for r in data}
 dump(D/'sample.json',dict(ids=sample,seed=42,population=len(data),eligible=len(retained),unique_full_texts=len(groups),duplicate_groups=sum(len(g)>1 for g in groups.values()),raw_matched_gsm_rows=sum(len(g) for k,g in groups.items() if k in train_questions),bodies_with_different_questions=sum(len(v)>1 for v in bodies.values()),excluded=exc,input_sha256=[digest(user_text(by_id[i]['Body'],by_id[i]['Question'])) for i in sample]))
 files=['plan.yaml','models.json','preflight.json','materials.csv','data_source.json','sample.json','input_test.json','scorer_tests.json','common4.py','grading.py','data4.py','freeze4.py','worker.py','budget4.py','run']
 dump(D/'lock.json',dict(parent_sha=PARENT,source_sha=src['sha256'],template_sha=parent['template_sha'],prompt=cfg['prompt'],generation=parent['generation'],instances=KEYS,files={n:sha(D/n) for n in files},sample_ids=sample,batches=[96,96,8],budget_seconds=1800))
 (D/'lock.sha256').write_text(sha(D/'lock.json')+'\n')
 print('Frozen',sha(D/'lock.json'),'eligible',len(retained),'exclusions',len(exc))
if __name__=='__main__':main()

