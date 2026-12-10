"""Text-only extraction. Scoring receives the original full GSM8K solution separately."""
import re,importlib.util
from fractions import Fraction
from decimal import Decimal
import yaml
from io3 import D
from opd.data import answer
TASK=yaml.safe_load((D/'sources/lm_eval__tasks__gsm8k__gsm8k.yaml').read_text())
COLUMNS=('historical','gsm_original','harness_strict','harness_flexible','explicit')
MARK=re.compile(r'#### (\-?[0-9\.\,]+)')
STRICT=re.compile(r'(?m)^\s*####\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*\Z')
FIELD=re.compile(r'(?im)(?:^[ \t]*####[ \t]*|(?:^|(?<=[.!?])\s+)[ \t]*(?:the\s+)?(?:final\s+answer|answer)\s*(?:is\b|[:=])\s*)')
BOX=re.compile(r'\\boxed\s*\{')
NUM=r'[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)'
_spec=importlib.util.spec_from_file_location('gsm_reference',D/'sources/gsm_original.py')
_gsm=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_gsm)
def numeric(s):
 s=s.strip()
 m=re.fullmatch(r'\\(?:d?frac)\{('+NUM+r')\}\{('+NUM+r')\}',s)
 if not m:m=re.fullmatch('('+NUM+r')\s*/\s*('+NUM+')',s)
 try:
  if m:return str(Fraction(Decimal(m[1].replace(',','')))/Fraction(Decimal(m[2].replace(',',''))))
  if re.fullmatch(NUM,s):return str(Fraction(Decimal(s.replace(',',''))))
 except (ArithmeticError,ValueError):pass
 return None
def record(text,span,val,reason=None,**extra):
 return dict(value=val,span=span,fragment=text[slice(*span)] if span else None,reason=reason,**extra)
def explicit(text):
 candidates=[];bad=[]
 def add(a,b,body,style):
  v=numeric(body);r=record(text,[a,b],v,None if v is not None else 'unit_or_non_scalar_or_incomplete',style=style)
  candidates.append(r)
  if v is None:bad.append(r)
 for m in BOX.finditer(text):
  depth=1;i=m.end()
  while i<len(text) and depth:
   depth+=(text[i]=='{')-(text[i]=='}');i+=1
  if depth:
   candidates.append(record(text,[m.start(),len(text)],None,'unclosed_box'));bad.append(candidates[-1]);continue
  line=text[text.rfind('\n',0,m.start())+1:m.start()]
  if re.search(r'(?i)(?:intermediate(?: result)?|subtotal|step [0-9]+)\s*[:=]\s*$',line):
   bad.append(record(text,[m.start(),i],None,'process_box'));candidates.append(bad[-1]);continue
  add(m.start(),i,text[m.end():i-1],'boxed')
 for m in FIELD.finditer(text):
  end=text.find('\n',m.end());end=len(text) if end<0 else end
  body=text[m.end():end].strip()
  box=BOX.search(body)
  if box:
   if any(c.isalnum() for c in body[:box.start()]):
    bad.append(record(text,[m.start(),end],None,'ambiguous_field_before_box'));candidates.append(bad[-1])
   continue
  body=body.removesuffix('.').strip()
  add(m.start(),end,body,'field')
 if not candidates:return record(text,None,None,'no_explicit_final',candidates=[])
 if bad:return record(text,None,None,bad[0]['reason'],candidates=candidates)
 if len({r['value'] for r in candidates})!=1:return record(text,None,None,'conflicting_explicit_values',candidates=candidates)
 last=max(candidates,key=lambda r:r['span'][1])
 if not re.fullmatch(r'(?:\s|\\[\]\)]|[$*.!])+|',text[last['span'][1]:]):
  return record(text,None,None,'nonterminal_or_unit_ambiguous',candidates=candidates)
 return {**last,'candidates':candidates}
def norm_h(s):
 for pat in TASK['metric_list'][0]['regexes_to_ignore']:s=re.sub(pat,'',s)
 return s.lower()
def extract(text):
 old=answer(text);m=STRICT.search(text) if old is not None else None
 out={'historical':record(text,list(m.span(1)) if m else None,old,None if old is not None else 'missing_strict_final_line')}
 m=MARK.search(text);out['gsm_original']=record(text,list(m.span(1)) if m else None,m[1].replace(',','') if m else None,None if m else 'no_first_marker')
 for k,spec in zip(COLUMNS[2:4],TASK['filter_list']):
  opts=spec['filter'][0];ms=list(re.finditer(opts['regex_pattern'],text))
  m=ms[opts.get('group_select',0)] if ms else None
  g=next((j for j in range(1,len(m.groups())+1) if m[j]),0) if m else 0
  out[k]=record(text,list(m.span(g)) if m else None,m[g].strip() if m else None,None if m else 'filter_fallback')
 out['explicit']=explicit(text)
 return out
def score(text,gold):
 out=extract(text);gt=MARK.search(gold);assert gt
 references=[answer(gold),gt[1].replace(',',''),norm_h(gold),norm_h(gold),numeric(gt[1])]
 for k,ref in zip(COLUMNS,references,strict=True):
  v=out[k]['value'];pred=norm_h(v if v is not None else '[invalid]') if k.startswith('harness') else v
  out[k].update(correct=bool(pred is not None and pred==ref),comparison_value=pred,reference=ref)
 observed=_gsm.extract_answer(text);flag=_gsm.is_correct(text,{'answer':gold})
 assert out['gsm_original']['value']==(None if observed==_gsm.INVALID_ANS else observed) and out['gsm_original']['correct']==flag
 out['gsm_original']['correct']=flag
 return out
