"""Create versioned correction overlays and a diff, keeping original sources intact."""
from paths import D
from pathlib import Path
import difflib

OLD_END=" return {**last,'candidates':candidates}"
NEW_END=r''' # Validate the whole boxed field, including earlier fields preceding the last candidate.
 boxes={r['span'][0]:r for r in candidates if r.get('style')=='boxed'}
 for field in FIELD.finditer(text):
  end=text.find('\n',field.end())
  if end<0:end=len(text)
  box=BOX.search(text,field.end(),end)
  if box is None:continue
  value=boxes[box.start()]
  left=text[field.end():box.start()]
  right=text[value['span'][1]:end]
  if (not re.fullmatch(r'(?:\s|[$*]|\\[\[(])*',left)
      or not re.fullmatch(r'(?:\s|[$*.!]|\\[\])])*',right)):
   return record(text,None,None,'non_scalar_boxed_field',candidates=candidates)
 for pos in boxes:
  prefix=text[text.rfind('\n',0,pos)+1:pos]
  prefix=re.sub(r'(?:\s|[$*]|\\[\[(])*$', '', prefix)
  if re.search(r'[+−*/×÷-]$',prefix):
   return record(text,None,None,'operator_outside_box',candidates=candidates)
  if re.search(r'(?i)(?:intermediate(?: result)?|subtotal|step [0-9]+)\s*[:=]$',prefix):
   return record(text,None,None,'process_box',candidates=candidates)
 return {**last,'candidates':candidates}'''
def main():
    orig=D/'original';new=D/'fixed';new.mkdir(exist_ok=True)
    patches=[]
    for name in ('scoring.py','portable/scoring.py','data.py','portable/gsm_original_core.py'):
        s=(orig/name).read_text(); out=s
        if name.endswith('scoring.py'):
            assert s.count(OLD_END)==1
            out=s.replace(OLD_END,NEW_END)
        elif name=='data.py':
            old='    return str(Decimal(match.group(1).replace(",", "")).normalize())'
            assert old in s
            out=s.replace('from decimal import Decimal','from decimal import Decimal, localcontext').replace(old,'''    value = Decimal(match.group(1).replace(",", ""))
    if value.is_zero():
        return "0"
    with localcontext() as context:
        context.prec = max(context.prec, len(value.as_tuple().digits))
        return str(value.normalize())''')
        p=new/name;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(out)
        patches.extend(difflib.unified_diff(s.splitlines(True),out.splitlines(True),'original/'+name,'fixed/'+name))
    (D/'scorers.patch').write_text(''.join(patches))
if __name__=='__main__':main()

