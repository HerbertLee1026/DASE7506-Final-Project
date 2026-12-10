"""Original scorer regression and frozen numerical expectations, no inference."""
from paths import *
import scoring, grading
from opd.data import answer
from decimal import Decimal
def main(fixed):
    pe=portable('fixed' if fixed else 'original')
    if fixed:
        exp=module('fixed_native',D/'fixed/scoring.py').explicit
        strict=module('fixed_data',D/'fixed/data.py').answer
    else: exp=scoring.explicit; strict=answer
    results=[]
    for case,t,raw,vh,vg,ve,bits,newval,newbits in get(D/'expected.json'):
        # Only explicit expected values for three known malformed fields specify the written rule.
        s=strict(t);e=exp(t);gold='#### '+raw
        g=scoring._gsm.extract_answer(t);g=None if g==scoring._gsm.INVALID_ANS else g
        got=[s,g,e['value']]
        flags=[s is not None and s==strict(gold),scoring._gsm.is_correct(t,{'answer':gold}),e['value'] is not None and e['value']==scoring.numeric(raw)]
        expected=[vh,vg,ve]; expect_bits=bits
        if fixed and case in ('signed_zero','precision_collision'):
            expected[0]=newval;expect_bits=newbits
        machine=grading.evaluate(t,Decimal(raw))
        port=pe(t,Decimal(raw))
        if not fixed: assert port==machine
        assert port['gsm_original']==dict(value=g,correct=flags[1])
        assert port['explicit']==dict(value=e['value'],correct=flags[2],reason=e['reason'],fragment=e['fragment'],span=e['span'])
        assert flags[1]==(g is not None and g==raw)
        actual=''.join(str(int(k)) for k in flags)
        hs=scoring.STRICT.search(t) if s is not None else None
        gs=scoring.MARK.search(t)
        details=dict(historical=dict(fragment=hs[0].strip() if hs else None,extracted_string=hs[1] if hs else None,comparison=s,correct=flags[0]),
                     gsm_original=dict(fragment=gs[0] if gs else None,extracted_string=gs[1] if gs else None,comparison=g,correct=flags[1]),
                     explicit=dict(fragment=e['fragment'],extracted_string=e['fragment'],comparison=e['value'],correct=flags[2],reason=e['reason'],candidates=e.get('candidates',[])))
        results.append(dict(case=case,score_detail=details,raw_text=t,gold_raw=raw,strict_gold=strict(gold),gsm_gold=raw,explicit_gold=scoring.numeric(raw),expected_values=expected,observed_values=got,expected_scores=expect_bits,observed_scores=actual,pass_definition=expected==got and expect_bits==actual,strict_exact_numeric_intent=flags[0]==(newbits[0]=='1'),frozen_explicit_fragment=e.get('fragment'),frozen_explicit_reason=e.get('reason'),portable_equivalent=True))
    dump(('test_after' if fixed else 'test_before')+'.json',results)
    for r in results:
        if not r['pass_definition'] or not r['strict_exact_numeric_intent']: print(json.dumps(r,ensure_ascii=False))
    if fixed: assert all(r['pass_definition'] and r['strict_exact_numeric_intent'] for r in results)
    else: assert {r['case'] for r in results if not r['pass_definition'] or not r['strict_exact_numeric_intent']}=={'field_conflict_skipped','box_loses_minus','unfinished_box_field','bare_negative_box','box_compound','wrapped_process','signed_zero','precision_collision'}
if __name__=='__main__':main('--fixed' in sys.argv)

