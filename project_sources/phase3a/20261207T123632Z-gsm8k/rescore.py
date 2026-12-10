from collections import Counter,defaultdict
import random,sys,statistics
from io3 import *
from scoring import score,COLUMNS
from opd.data import answer,read_split
from transformers import AutoTokenizer
def main():
 lockhash=sha(D/'protocol.lock.yaml');assert lockhash==(D/'protocol.lock.sha256').read_text().strip()
 lock=read(D/'protocol.lock.yaml');assert lock['files']['scoring.py']==sha(D/'scoring.py')
 specs=lock['models'];ids=lock['validation_ids']
 docs=read_split(CFG['dataset'],'train');tok=AutoTokenizer.from_pretrained(CFG['student'],local_files_only=True)
 checks=[];frames=[];flagged=[]
 sys.path.insert(0,str(D/'scorer_tests'));from check import refs
 with (D/'rescores.jsonl').open('w') as stream:
  for key,s in specs.items():
   if not s['historical_rows']:continue
   p=Path(s['run']);hist=rows(p/'predictions.jsonl')
   assert [r['row'] for r in hist]==ids
   src=sha(p/'predictions.jsonl')
   counts=Counter()
   for j,q in enumerate(hist):
    text=q['raw'];i=q['row'];gold=docs[i]['answer']
    assert docs[i]['question']==q['question'] and tok.decode(q['token_ids'],skip_special_tokens=True)==text
    out=score(text,gold);ref=refs(text,gold)
    assert all((out[m]['value'],out[m]['correct'])==v for m,v in zip(COLUMNS[:4],ref,strict=True))
    assert out['historical']['correct']==q['correct'] and out['historical']['value']==q['answer'] and out['historical']['reference']==q['gold']
    assert q['length']==len(q['token_ids']) and q['hit_cap']==(q['length']==512) and q['stopped_on_eos']==(q['token_ids'][-1] in [151643,151645])
    reason='eos' if q['stopped_on_eos'] else 'length' if q['hit_cap'] else 'unknown'
    x=dict(instance=key,seed=int(key.split('-')[1]),split='historical_validation',source=str(p/'predictions.jsonl'),source_sha=src,source_line=j+1,protocol_sha=lockhash,gold_raw=gold,scores=out,finish_reason=reason,semantic_completion='unknown_pending_human',strict_line=q['answer'] is not None,**q)
    stream.write(json.dumps(x,ensure_ascii=False)+'\n')
    frames.append(x);counts['n']+=1;counts['correct']+=q['correct'];counts['parsed']+=q['answer'] is not None
    flex=out['harness_flexible'];exp=out['explicit'];last=flex['span']
    if last and (flex['correct']!=exp['correct'] or (not exp['value'] and not out['historical']['value'])):
     frag=text[max(0,last[0]-40):min(len(text),last[1]+40)]
     pointer='unconfirmed_number_without_explicit_final' if exp['value'] is None else 'disagreement_with_explicit_final'
     flagged.append(dict(instance=key,row=i,flex=flex['value'],flex_correct=flex['correct'],explicit=exp['value'],explicit_correct=exp['correct'],location=last,surrounding=frag,automatic_category=pointer,human_confirmed=None))
   expected=read(p/'result.json');ref=expected.get('validation',expected.get('evaluation'));assert counts['correct']==ref['correct'] and counts['parsed']==ref['parsed']
   checks.append(dict(instance=key,**counts))
 table(D/'historical_validation_reproduction.csv',checks)
 with (D/'flexible_candidates.jsonl').open('w') as dst:
  for q in flagged:dst.write(json.dumps(q,ensure_ascii=False)+'\n')
 for x in rows(D/'rows/development.jsonl'):
  if x['layout']=='mixed':
   frames.append(dict(**x,split='development',scores=score(x['raw'],docs[x['row']]['answer'])))
 rng=random.Random(369018);strata=defaultdict(list)
 for x in frames:
  sc=x['scores']
  if x['split']=='development':tag='development'
  elif int(digest(x['instance']+':'+str(x['row']))[:8],16)%2==0:tag='random_validation_frame'
  elif x['hit_cap']:tag='at_cap'
  elif len({v['correct'] for v in sc.values()})>1:tag='scorer_disagreement'
  elif any(v['value'] is None for v in sc.values()):tag='unparsed'
  else:tag='other'
  strata[tag].append(x)
 quotas=dict(development=4,random_validation_frame=24,at_cap=8,scorer_disagreement=10,unparsed=10,other=4)
 chosen=[]
 for tag,frame in strata.items():
  n=min(quotas[tag],len(frame))
  for x in rng.sample(frame,n):chosen.append((x,tag,n,len(frame)))
 rng.shuffle(chosen);ids=set()
 with (D/'blind_review.jsonl').open('w') as public,(D/'review/private_map.jsonl').open('w') as private:
  for x,tag,k,n in chosen:
   b=f'R{rng.getrandbits(48):012X}';assert b not in ids;ids.add(b)
   public.write(json.dumps(dict(blind_id=b,question=x['question'],response=x['raw']),ensure_ascii=False)+'\n')
   private.write(json.dumps(dict(blind_id=b,split=x['split'],instance=x['instance'],row=x['row'],stratum=tag,sampled=k,frame=n,inclusion_probability=k/n,seed=369018,gold_raw=docs[x['row']]['answer']))+'\n')
 for name in ['reviewer_A','reviewer_B','adjudication']:
  sheet=D/'review'/f'{name}.csv'
  if sheet.exists():
   assert {r['blind_id'] for r in csvs(sheet)}==ids, 'Existing human worksheet does not match this audit'
  else:
   table(sheet,[dict(blind_id=i,explicit_final_number='',complete='',conflict='',notes='') for i in sorted(ids)])
 print('reproduced',sum(x['n'] for x in checks),'blind',len(chosen),'flagged',len(flagged))
if __name__=='__main__':main()
