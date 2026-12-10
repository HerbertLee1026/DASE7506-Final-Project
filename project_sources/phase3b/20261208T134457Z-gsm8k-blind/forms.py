"""Shared field layout and read-only workbook validation utilities."""
from pathlib import Path
import csv, hashlib, json
from fractions import Fraction
from decimal import Decimal, InvalidOperation
import re
ROOT=Path(__file__).resolve().parent
AUDIT=ROOT.parent.parent/'phase3a/20261207T123632Z-gsm8k'
LOCK='d585cd0abf3dbd6f2b7a0a371ca3808e2a80b24b13e99a840b3fd96a9b80211f'
FIELDS=['盲 ID','题目','完整模型回答','结论状态','模型最终答数（原表达）','规范化数值','单位或百分比语义','证据原文','回答是否结束','仅残留算式','简短理由']
STATUS=['唯一明确','未给最终答案','多个结论冲突','无法判断']
YN=['是','否','无法判断']
RECEIPT=['分工','评审者代号','本人独立填写','看过金标、机器结果或另一份意见','完成日期','意外接触说明（如有）']
COLS=['historical','gsm_original','harness_strict','harness_flexible','explicit']
def sha(p):
 with Path(p).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def csvrows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def lines(p):
 with Path(p).open(encoding='utf-8') as f:
  for line in f:
   if line.strip():yield json.loads(line)
def table(p,fields,rows):
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def json_out(p,value):
 Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def num(s):
 """A finite decimal or ratio of two integers, no floating-point comparison."""
 s=str(s).strip().replace('−','-')
 if re.fullmatch(r'[+-]?\d+/[+-]?\d+',s):
  a,b=s.split('/');return Fraction(int(a),int(b))
 if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)',s):raise ValueError('应为十进制数或整数分数')
 return Fraction(Decimal(s))
def quantity(n,unit):
 unit=unit.strip().casefold()
 if unit in {'%', '百分比', '百分数'}:return num(n)/100,'比例'
 if unit in {'比例','比率'}:return num(n),'比例'
 return num(n),unit

