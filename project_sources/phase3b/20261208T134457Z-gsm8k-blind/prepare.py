"""Verify the original sample and build two independent, reviewer-safe packets."""
import os,shutil,zipfile,io,math
from collections import Counter,defaultdict
from decimal import Decimal
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Alignment,PatternFill,Font
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter
from forms import *
D=ROOT;A=AUDIT
def workbook(role,ids,blind,path):
 wb=Workbook();ws=wb.active;ws.title='逐条评审';ws.append(FIELDS)
 for i in ids:ws.append([i,blind[i]['question'],blind[i]['response']]+[None]*8)
 ws.freeze_panes='D2';ws.sheet_view.zoomScale=85
 for idx,width in enumerate([19,55,95,21,29,18,25,65,18,18,48],1):ws.column_dimensions[get_column_letter(idx)].width=width
 for cell in ws[1]:cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='25465A')
 ws.row_dimensions[1].height=25
 for row in list(ws.rows)[1:]:
  ws.row_dimensions[row[0].row].height=115
  for cell in row:
   cell.number_format='@';cell.alignment=Alignment(wrap_text=True,vertical='top')
   if cell.column>=4:cell.fill=PatternFill('solid',fgColor='EFF8E9')
 for letter,opts in [('D',STATUS),('I',YN),('J',YN)]:
  v=DataValidation(type='list',formula1='"'+','.join(opts)+'"',allow_blank=True,showErrorMessage=True);v.error='请从列表选择';ws.add_data_validation(v);v.add(f'{letter}2:{letter}61')
 att=wb.create_sheet('提交确认')
 for label in RECEIPT:att.append([label,role if label=='分工' else None])
 att.column_dimensions['A'].width=46;att.column_dimensions['B'].width=58
 for row in att.rows:
  for c in row:c.number_format='@'
 wb.properties.creator='研究协调人';wb.properties.lastModifiedBy=None
 wb.save(path)
def check_package(path,role,blind):
 with zipfile.ZipFile(path) as z:
  assert set(z.namelist())=={f'评审{role}.xlsx','填写说明.txt','阅读原文.jsonl'} and z.testzip() is None
  originals=[json.loads(s) for s in z.read('阅读原文.jsonl').splitlines()];assert {r['blind_id']:r for r in originals}==blind
  content=z.read(f'评审{role}.xlsx')
  with zipfile.ZipFile(io.BytesIO(content)) as book:
   assert not any(any(term in f for term in ['externalLink','comments','vbaProject','hidden']) for f in book.namelist())
  wb=load_workbook(io.BytesIO(content),data_only=False)
  assert wb.sheetnames==['逐条评审','提交确认'] and not wb.defined_names
  for ws in wb:
   assert ws.sheet_state=='visible' and not any(q.hidden for q in ws.column_dimensions.values()) and not any(q.hidden for q in ws.row_dimensions.values())
   assert all(c.hyperlink is None and c.comment is None and c.data_type!='f' for row in ws for c in row)
  ws=wb.worksheets[0];assert list(next(ws.values))==FIELDS and ws.max_row==61 and ws.max_column==len(FIELDS)
  seen=set()
  for i,q,ans,*empty in list(ws.values)[1:]:
   assert i not in seen and q==blind[i]['question'] and ans==blind[i]['response'] and not any(empty);seen.add(i)
  assert seen==set(blind)
def main():
 os.umask(0o077)
 idx={r['path']:r['sha256'] for r in csvrows(A/'evidence_index.csv')};inputs=[]
 def check(n):
  p=A/n;h=sha(p);expected=idx.get(n)
  assert n=='evidence_index.csv' or h==expected,(n,expected,h)
  inputs.append({'file':n,'bytes':p.stat().st_size,'sha256':h,'phase3a_sha256':expected or 'index itself'});return p
 for name in ['phase3a_report.md','summary.csv','failures.csv','evidence_index.csv','protocol.lock.sha256','rescore.py','receipts/analysis_counts.json','scorer_tests/development.json','generation_changes.jsonl']:
  check(name)
 lockp=check('protocol.lock.yaml');lock=json.loads(lockp.read_text());assert sha(lockp)==LOCK==(A/'protocol.lock.sha256').read_text().strip()
 assert (lock['primary'],lock['longitudinal'])==('gsm_original','historical') and lock['columns']==COLS
 base=list(lines(check('blind_review.jsonl')));blind={b['blind_id']:b for b in base}
 assert len(blind)==len(base)==60 and all(set(b)=={'blind_id','question','response'} and b['question'].strip() and b['response'].strip() for b in base)
 mp=check('review/private_map.jsonl');mapping=list(lines(mp));assert len(mapping)==60 and {v['blind_id'] for v in mapping}==set(blind)
 assert len({(v['split'],v['instance'],v['row']) for v in mapping})==60
 tables={}
 for field in ('reviewer_A','reviewer_B','adjudication'):
  existing=csvrows(check('review/'+field+'.csv'));assert len(existing)==60 and {x['blind_id'] for x in existing}==set(blind)
  assert all(not any(v.strip() for k,v in x.items() if k!='blind_id') for x in existing),'original human entries found: preserve and verify provenance before repackaging'
  tables[field]=[x['blind_id'] for x in existing]
 hlist=list(lines(check('rescores.jsonl')));hmap={(q['instance'],q['row']):q for q in hlist}
 assert len(hmap)==len(hlist)==3400
 dev={ (x['instance'],x['row']):x for x in lines(check('rows/development.jsonl')) if x['layout']=='mixed'}
 dv={(x['instance'],x['row']):x['values'] for x in json.loads((A/'scorer_tests/development.json').read_text()) if x['layout']=='mixed'};assert len(dv)==len(dev)==4
 allchanges=list(lines(A/'generation_changes.jsonl'));assert len(allchanges)==3400 and all(not x['raw_changed'] and not x['tokens_changed'] for x in allchanges)
 for instance in lock['instances']:
  group=list(lines(check(f'rows/{instance}.jsonl')));assert [q['row'] for q in group]==lock['validation_ids']
  for q in group:
   old=hmap[instance,q['row']];assert (q['question'],q['raw'],q['token_ids'],q['scores'])==(old['question'],old['raw'],old['token_ids'],old['scores'])
 metrics=csvrows(A/'summary.csv')
 for c,correct,parsed in zip(COLS,[423,446,475,1680,657],[931,1013,1013,3400,1385],strict=True):
  assert sum(q['scores'][c]['correct'] for q in hlist)==correct and sum(q['scores'][c]['value'] is not None for q in hlist)==parsed
  group=[x for x in metrics if x['source']=='historical_validation' and x['column']==c]
  assert len(group)==17 and sum(int(x['correct']) for x in group)==correct and sum(int(x['parsed']) for x in group)==parsed
 def tag(key,q):
  if key[0]=='development':return 'development'
  if int(hashlib.sha256((q['instance']+':'+str(q['row'])).encode()).hexdigest()[:8],16)%2==0:return 'random_validation_frame'
  if q['hit_cap']:return 'at_cap'
  if len({v['correct'] for v in q['scores'].values()})>1:return 'scorer_disagreement'
  if any(v['value'] is None for v in q['scores'].values()):return 'unparsed'
  return 'other'
 frame=Counter(tag(('historical_validation',),x) for x in hlist);frame['development']=len(dev)
 selected=Counter((v['stratum'] for v in mapping));st=Counter(v['split'] for v in mapping)
 hist_only=sum(q['scores']['harness_flexible']['correct'] and not any(q['scores'][c]['correct'] for c in COLS if c!='harness_flexible') for q in hlist);assert hist_only==984
 records=[];links=Counter()
 for m in mapping:
  k=(m['instance'],m['row']);validation=m['split']=='historical_validation'
  assert validation or m['split']=='development';q=hmap[k] if validation else dev[k];sc=q['scores'] if validation else dv[k];b=blind[m['blind_id']]
  assert q['raw']==b['response'] and q['question']==b['question'] and list(sc)==COLS
  if validation:assert m['gold_raw']==q['gold_raw']
  assert Decimal(m['gold_raw'].strip().splitlines()[-1].split('####')[-1].strip().replace(',',''))==Decimal(sc['historical']['reference'])
  stratum=tag((m['split'],),q); assert stratum==m['stratum'] and m['seed']==369018 and m['sampled']==selected[stratum] and m['frame']==frame[stratum] and math.isclose(m['inclusion_probability'],selected[stratum]/frame[stratum])
  only=sc['harness_flexible']['correct'] and not any(sc[c]['correct'] for c in COLS if c!='harness_flexible')
  links[m['split']]+=1
  records.append(dict(**m,scores=sc,flexible_only=only,question_sha256=hashlib.sha256(b['question'].encode()).hexdigest(),response_sha256=hashlib.sha256(b['response'].encode()).hexdigest()))
 assert st==links=={'development':4,'historical_validation':56}
 private=D/'private';shutil.copyfile(mp,private/'original_mapping.jsonl')
 with (private/'joined_sample.jsonl').open('w') as out:
  for v in records:out.write(json.dumps(v,ensure_ascii=False)+'\n')
 table(private/'sampling.csv',['split','stratum','sample_n','frame_n','conditional_inclusion_probability','flexible_only_in_sample'],[dict(split='development' if s=='development' else 'historical_validation',stratum=s,sample_n=n,frame_n=frame[s],conditional_inclusion_probability=n/frame[s],flexible_only_in_sample=sum(v['flexible_only'] for v in records if v['stratum']==s)) for s,n in sorted(selected.items())])
 table(D/'input_hashes.csv',['file','bytes','sha256','phase3a_sha256'],inputs)
 for role in ('A','B'):
  name=f'评审{role}.xlsx';p=D/'handoff'/name
  workbook(role,tables['reviewer_'+role],blind,p)
  zp=D/'handoff'/f'评审{role}.zip'
  with zipfile.ZipFile(zp,'x',compression=zipfile.ZIP_DEFLATED) as z:
   z.write(p,name);z.write(D/'reviewer_instructions.txt','填写说明.txt');z.write(A/'blind_review.jsonl','阅读原文.jsonl')
  check_package(zp,role,blind);p.unlink()
 json_out(D/'preparation.json',dict(audit_id=lock['audit'],lock_sha256=LOCK,principal=lock['primary'],longitudinal=lock['longitudinal'],unique_blind_ids=60,canonical_validation_population=3400,identical_reruns_excluded=3400,source_counts=dict(st),strata=dict(selected),historical_source_distinct_question_ids=len({m['row'] for m in mapping if m['split']=='historical_validation'}),dev_distinct_question_ids=len({m['row'] for m in mapping if m['split']=='development'}),input_files_verified=len(inputs),flexible_only_population=hist_only,resources=dict(npu_hours=0,model_forwards=0,model_downloads=0,generated_trajectories=0,training_steps=0)))
if __name__=='__main__':main()

