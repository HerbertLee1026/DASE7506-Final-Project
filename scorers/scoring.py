import re
from decimal import Decimal
from fractions import Fraction
import gsm_original_core as _gsm

FIELD=re.compile(r'(?im)(?:^[ \t]*####[ \t]*|(?:^|(?<=[.!?])\s+)[ \t]*(?:the\s+)?(?:final\s+answer|answer)\s*(?:is\b|[:=])\s*)')

BOX=re.compile(r'\\boxed\s*\{')

NUM=r'[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)'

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
