"""Intake only. Uses only the blind packet, never opens the private key or gold."""
from collections import Counter,defaultdict
from datetime import date
from io import BytesIO
from zipfile import ZipFile
import os
from openpyxl import load_workbook
from forms import *
D=ROOT
def text(v):return '' if v is None else str(v).strip()
def inspect(role,canonical,issues):
 folder=D/'returns'/role;files=sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith(('~$','.')))
 result=dict(files=len(files),declared=False,reviewer='',valid={},hashes=[],nonblank=0,readable=False)
 def problem(kind,detail='',ids=''):issues.append(dict(role=role,kind=kind,blind_id=ids,detail=detail))
 for f in files:
  data=f.read_bytes();h=hashlib.sha256(data).hexdigest();result['hashes'].append(h)
  dest=D/'private'/'received'/role/h/f.name;dest.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists():
   with dest.open('xb') as fp:fp.write(data)
  assert sha(dest)==h
 if not files:problem('缺表');return result
 if len(files)!=1 or files[0].suffix.lower()!='.xlsx':problem('需确认提交版本','仅处理单一 xlsx；全部原件已按哈希归档');return result
 try:
  wb=load_workbook(BytesIO(data),data_only=False,keep_links=False)
  ws=wb['逐条评审'];att=wb['提交确认']
  if list(next(ws.values))!=FIELDS:raise ValueError('表头变动')
  receipt={r[0]:text(r[1]) for r in att.values};person=receipt['评审者代号']
  result['reviewer']=person;result['readable']=True
  if receipt['分工']!=role:problem('角色不符')
  elif receipt['看过金标、机器结果或另一份意见']=='是' or receipt['意外接触说明（如有）'] not in ('','无','无意外接触'):
   problem('意外揭盲或需核实范围',receipt['意外接触说明（如有）'] or '协调人核查影响范围')
  elif receipt['本人独立填写']!='是' or receipt['看过金标、机器结果或另一份意见']!='否' or not person or not receipt['完成日期']:
   problem('来源待确认','需具名或可核实代号、日期、独立及未揭盲声明')
  else:
   date.fromisoformat(receipt['完成日期'][:10]);result['declared']=True
  data_rows=list(ws.rows)[1:];freq=Counter(text(rr[0].value) for rr in data_rows)
  for i in canonical.keys()-freq.keys():problem('缺行',ids=i)
  for rr in data_rows:
   i=text(rr[0].value)
   if not i and all(v.value is None for v in rr):continue
   if i not in canonical:problem('非原始ID',ids=i);continue
   if freq[i]!=1:problem('重复ID',ids=i);continue
   if (rr[1].value,rr[2].value)!=(canonical[i]['question'],canonical[i]['response']):problem('题面或回答变动',ids=i);continue
   if any(cell.data_type=='f' for cell in rr):problem('含公式','需要原文字段',i);continue
   fields=[text(c.value) for c in rr[3:]]
   if not any(fields):continue
   result['nonblank']+=1
   status,raw,n,unit,quote,complete,expr,why=fields
   if status not in STATUS or complete not in YN or expr not in YN or not why or not quote or quote not in rr[2].value:
    problem('缺项或引文无法定位',ids=i);continue
   if status==STATUS[0]:
    try:
     if not raw or not unit:raise ValueError()
     qty=quantity(n,unit)
    except (ValueError,ArithmeticError):problem('明确结论缺少原表达、可核对数值或单位',ids=i);continue
   elif raw or n or unit:problem('非唯一结论的数值栏需核对',ids=i);continue
   else:qty=None
   result['valid'][i]=dict(status=status,raw=raw,n=n,unit=unit,quote=quote,complete=complete,expression=expr,reason=why,qty=qty)
 except Exception as exc:
  problem('无法读取或结构有误',str(exc));result['declared']=False
 return result
def main():
 os.umask(0o077)
 with ZipFile(D/'handoff/评审A.zip') as z:canonical={r['blind_id']:r for r in map(json.loads,z.read('阅读原文.jsonl').splitlines())}
 assert len(canonical)==60
 issues=[];result={r:inspect(r,canonical,issues) for r in ('A','B')}
 a,b=result['A'],result['B'];qualified=a['declared'] and b['declared'] and a['reviewer']!=b['reviewer']
 if a['declared'] and b['declared'] and not qualified:issues.append(dict(role='A+B',kind='两位评审代号相同',blind_id='',detail='需人工核实独立来源'))
 paired=sorted(a['valid'].keys()&b['valid'].keys()) if qualified else []
 disagreements=[];scores=defaultdict(list)
 for i in paired:
  x,y=a['valid'][i],b['valid'][i];why=[]
  for name,u,v in [('是否唯一明确',x['status']==STATUS[0],y['status']==STATUS[0]),('四类状态',x['status'],y['status']),('是否结束',x['complete'],y['complete']),('仅残留算式',x['expression'],y['expression'])]:
   scores[name].append(u==v)
   if u!=v:why.append(name)
  if x['qty'] is not None and y['qty'] is not None:
   if x['qty'][1]!=y['qty'][1]:why.append('单位语义待裁决')
   else:
    eq=x['qty'][0]==y['qty'][0];scores['两人明确且单位可比时数值等价'].append(eq)
    if not eq:why.append('数值不等价')
  if '无法判断' in [x['status'],y['status']]:why.append('不确定')
  if why:disagreements.append(dict(blind_id=i,待决项目='、'.join(why),A状态=x['status'],B状态=y['status'],A原表达=x['raw'],B原表达=y['raw'],A单位=x['unit'],B单位=y['unit'],A引文=x['quote'],B引文=y['quote'],A理由=x['reason'],B理由=y['reason'],人工裁决='',裁决依据=''))
 received=sum(q['files']>0 for q in result.values());label='已准备，待双人独立评审' if not received else '已登记回表，待补齐或核实' if len(paired)<60 else '独立双审已齐，待协调人核实来源并冻结人工结论'
 parent=D/'private'/'intake';parent.mkdir(exist_ok=True)
 # An identical submission regenerates only machine-derived status, never human adjudication fields.
 stamp=hashlib.sha256(json.dumps({r:result[r]['hashes'] for r in ('A','B')},sort_keys=True).encode()).hexdigest()[:16]
 version=parent/stamp;version.mkdir(exist_ok=True)
 agreement=[dict(metric=k,agree=sum(scores[k]),applicable=len(scores[k]),rate=(sum(scores[k])/len(scores[k]) if scores[k] else 'NA')) for k in ['是否唯一明确','四类状态','两人明确且单位可比时数值等价','是否结束','仅残留算式']]
 table(version/'review_agreement.csv',list(agreement[0]),agreement)
 table(version/'intake_issues.csv',['role','kind','blind_id','detail'],issues)
 path=version/'待裁决.csv'
 if not path.exists():table(path,['blind_id','待决项目','A状态','B状态','A原表达','B原表达','A单位','B单位','A引文','B引文','A理由','B理由','人工裁决','裁决依据'],disagreements)
 status=dict(state=label,returned_roles=received,declared_independent_roles=sum(q['declared'] for q in result.values()),completed_pairs=len(paired),disagreement_or_uncertain_ids=[x['blind_id'] for x in disagreements],intake_directory=str(version.relative_to(D)),roles={r:dict(files=q['files'],valid_rows=len(q['valid']),nonblank_rows=q['nonblank'],sha256=q['hashes']) for r,q in result.items()})
 json_out(version/'status.json',status);json_out(D/'return_status.json',status)
 table(D/'review_agreement.csv',list(agreement[0]),agreement)
 print(label);print('收到回表的角色数',received,'，有效双审行',len(paired),'/ 60');print('记录',version)
if __name__=='__main__':main()

