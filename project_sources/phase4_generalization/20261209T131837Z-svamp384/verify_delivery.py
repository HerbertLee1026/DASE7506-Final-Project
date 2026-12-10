"""Verify released external scores, item pair counts, source hashes, and resource coverage."""
from collections import Counter,defaultdict
import csv,json,re
from common_ext import *
def verify():
    lk,h=locked()
    resources=read(D/'resources.json'); samples=read(D/'sample.json')
    assert resources['predictions_sha']==sha(D/'svamp_predictions.jsonl.gz')
    assert resources['npu_wall_s']<=1800 and not resources['download_bytes'] and not resources['new_training_steps']
    archive=compressed_rows(D/'svamp_predictions.jsonl.gz')
    answer_flags={}; status=Counter()
    for q in archive:
        ds='SVAMP_'+q['split'];k=q['instance'];i=q['id']; key=ds,k,i
        assert key not in answer_flags and i in samples[q['split']]['ids']
        answer_flags[key]={c:q['scores'][c]['correct'] for c in METRICS}
        status[ds,k]+=1
    assert len(answer_flags)==5800 and set(status.values())=={200}
    assert len(status)==29 and len(samples['seen']['ids'])==len(samples['new']['ids'])==200
    assert set(samples['seen']['ids']).isdisjoint(samples['new']['ids'])
    assert sum(q['source']=='new_generation' for q in archive)==3800
    assert sum(q['source']=='historical_reused' for q in archive)==2000
    assert {q['weight_sha'] for q in archive if q['source']=='new_generation'}=={x['sha256'] for x in read(D/'models.json').values()}
    for r in csvs(V/'model_checks.csv'):
        k=r['instance']
        if not(k in MODELS or k.startswith('E5-96-')):continue
        assert sha(r['predictions'])==r['prediction_sha']
        for q in rows(r['predictions']):
            answer_flags['GSM8K',k,q['row']]={c:q['scores'][c]['correct'] for c in METRICS}
    results=csvs(D/'phase4_results.csv'); pairs=csvs(D/'paired_comparisons.csv')
    for r in results:
        if r['row_type']=='instance':
            flags=[v[r['metric']] for (d,k,i),v in answer_flags.items() if (d,k)==(r['dataset'],r['instance'])]
            assert len(flags)==200 and sum(flags)==int(r['correct'])
    ev={(x['dataset'],x['comparison'],str(x['seed']),x['metric']):x for x in compressed_rows(D/'paired_question_ids.jsonl.gz')}
    for r in pairs:
        if r['row_type']!='seed':continue
        ds=r['dataset'];a,b=r['comparison'].split(' minus ');s=r['seeds'];c=r['metric']
        left=a+'-'+s; right=b+'-'+('42' if b=='E0-0' else s)
        ids=[i for (d,k,i) in answer_flags if d==ds and k==left]
        wins=[i for i in ids if answer_flags[ds,left,i][c] and not answer_flags[ds,right,i][c]]
        losses=[i for i in ids if answer_flags[ds,right,i][c] and not answer_flags[ds,left,i][c]]
        item=ev[ds,r['comparison'],s,c]
        assert wins==item['wins'] and losses==item['losses']
        assert (len(wins),len(losses),len(ids)-len(wins)-len(losses))==tuple(int(r[f]) for f in ('wins','losses','ties'))
        assert len(wins)-len(losses)==float(r['net_correct_questions_per_seed'])
    begin=[r for r in rows(D/'device_budget.jsonl') if r['event']=='begin']
    from datetime import datetime
    assert min(r['utc_unix'] for r in begin)>datetime.fromisoformat(lk['created_utc']).timestamp()
    logs=rows(D/'events.jsonl'); batches=[r for r in logs if r['event']=='batch']
    assert len(batches)==57 and len({(r['split'],r['key'],r['offset']) for r in batches})==57
    assert len(list((D/'batches').glob('*.intent')))==57
    assert not csvs(D/'failures.csv')
    report=(D/'phase4_generalization_report.md').read_text()
    for dest in re.findall(r'\[[^]]+\]\(([^)]+)\)',report):assert (D/dest).exists(),dest
    dump(D/'verification.json',dict(lock_sha=h,lock_precedes_first_device_attempt=True,unique_external_answers=len(archive),unique_new_generation=3800,old_answers_reused=2000,new_sample_model_instances=13,seen_model_instances=16,all_external_scores_checked=True,external_item_scores_checked=2*len(archive),paired_seed_rows_verified=len(ev),complete_inference_batches=len(batches),duplicate_keys=0,missing_batches=0))
    resources['end_usage']=usage();dump(D/'resources.json',resources)
    print('verified',len(archive),'external answers;',len(ev),'paired seed rows')
if __name__=='__main__':verify()

