"""Validate delivered scopes, spans, paired IDs and byte-for-byte archive copies."""
import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

d=Path(__file__).resolve().parent
p=d.parents[1]
def rows(name):
    with (d/name).open(newline='') as f:
        return list(csv.DictReader(f))
def core(r):
    return r['instance'].rsplit('-',1)[0] in {'E0-0','E5-384','E6-384','E6-96'}
all_rows=rows('validation_by_question.csv')
by_id={(r['instance'],int(r['row'])):r for r in all_rows}
assert len(by_id)==len(all_rows)==3400
sources={}
issues=rows('scorer_disagreements.csv')
assert {(r['instance'],int(r['row'])) for r in issues}=={k for k,v in by_id.items() if v['gsm_original_correct']!=v['explicit_correct']}
for r in issues:
    loc=r['source']
    if loc not in sources:
        sources[loc]=[json.loads(line) for line in Path(loc).read_text().splitlines()]
    src=sources[loc][int(r['source_line'])-1]
    assert src['row']==int(r['row']) and src['raw'].endswith(r['answer_tail'])
    for col in ('gsm_original','explicit'):
        span=json.loads(r[col+'_span'])
        assert r[col+'_fragment']==(src['raw'][slice(*span)] if span else '')
    for cand in json.loads(r['explicit_candidates']):
        span=cand['span']
        assert cand['fragment']==src['raw'][slice(*span)]
selected=[r for r in issues if core(r)]
with (d/'scorer_disagreements_core.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=selected[0].keys()); w.writeheader();w.writerows(selected)
pairs=rows('paired_questions.csv')
assert len({(r['reference'],r['seed'],r['row']) for r in pairs})==len(pairs)==1800
for r in pairs:
    a=by_id[r['left_instance'],int(r['row'])];b=by_id[r['right_instance'],int(r['row'])]
    for col in ('gsm_original','explicit'):
        assert r['left_'+col+'_correct']==a[col+'_correct'] and r['right_'+col+'_correct']==b[col+'_correct']
    assert int(r['change'])==int(r['explicit_net'])-int(r['gsm_net'])
assert rows('score_sensitive_questions.csv')==[r for r in pairs if int(r['change'])]
with gzip.open(d/'training_evidence.jsonl.gz','rt') as f:
    training=Counter((x['instance'],x['row']) for x in map(json.loads,f))
assert len(training)==12000 and max(training.values())==1
copied=[x for x in (d/'blind_archive').rglob('*') if x.is_file()]
assert all(x.read_bytes()==(p/x.relative_to(d/'blind_archive')).read_bytes() for x in copied)
for name in ('phase3a_report.md','phase3b_report.md'):
    for target in re.findall(r'\[[^]]+\]\(([^)]+)\)',(d/name).read_text()):
        assert (d/target).exists(),target
assert all(r['all_checks_passed']=='True' for r in all_rows)
assert not rows('failures.csv')
print(json.dumps(dict(complete=True,unique_validation_answers=len(all_rows),unique_questions=len({r['row'] for r in all_rows}),score_decisions=3*len(all_rows),mismatched_decisions=0,core_answers=sum(map(core,all_rows)),core_scorer_disagreements=len(selected),all_scorer_disagreements=len(issues),paired_questions_by_seed=len(pairs),score_sensitive_paired_observations=len(rows('score_sensitive_questions.csv')),training_trajectories=len(training),blind_archive_identical_files=len(copied),new_training_steps=0,new_forward_passes=0,new_downloads=0),indent=2))

