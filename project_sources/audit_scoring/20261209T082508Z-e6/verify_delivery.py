"""Validate the deliverable against the archived input hashes and the saved rows."""
from paths import *
from collections import Counter
import ast, re
def main():
    cfg=get(P/'configs/phase1.json')
    asset=P/'runs/20261205T134546Z-assets-26125202/assets.json'
    hist=get(asset);input_digests={}
    for kind,names in [('student',['config.json','generation_config.json','tokenizer.json','tokenizer_config.json','merges.txt','vocab.json']),('dataset',['train/state.json','train/data-00000-of-00001.arrow','train/dataset_info.json'])]:
        for n in names:
            file=Path(cfg[kind])/n;digest=sha(file);assert digest==hist[kind][n]['sha256'];input_digests[str(file)]=digest
    for r in csvs(H/'all_experiments.csv'):
        if (r['phase'],r['stage'],r['method'])==('2','train','E6'):
            m=get(P/r['path']/'meta.json');assert m['assets_sha']==sha(asset)
    for u,v in [(H/'report.py',D/'original/report.py'),(H/'phase2_report.md',D/'original/phase2_report.md'),(P/'opd/data.py',D/'original/data.py'),(A/'scoring.py',D/'original/scoring.py')]:
        assert sha(u)==sha(v)
    for row in csvs(D/'inputs.csv'):assert sha(Path(row['path']))==row['sha256']
    assert sha(A/'protocol.lock.yaml')=='d585cd0abf3dbd6f2b7a0a371ca3808e2a80b24b13e99a840b3fd96a9b80211f'
    assert sha(F/'lock.json')=='2d983018479abe0e15da63a72e1d38e086fc547c3045ea4dd16d91444a48c535'
    assert sha(ZIP)=='080832b0a64d6b036d5168ad7b52e1d350683a9370a953f4cbc5de97868f8b8a'
    rows=list(jsrows(D/'training_rows.jsonl.gz'));assert len(rows)==3000
    assert sum(x['eos_position_1based']==96 for x in rows)==len(csvs(D/'eos_at_96.csv'))==9
    assert Counter(r['actual_stop_reason'] for r in rows)=={'unknown':3000}
    assert sum(r['parse_stratum']=='neither' for r in rows)==2954
    assert len(get(D/'gold_tests.json'))==6 and get(D/'handoff_receipt.json')['byte_identical_output']
    comp=csvs(D/'evaluation_pairs.csv')
    assert all(r['old_'+k]==r['new_'+k] for r in comp for k in ('wins','losses','ties','delta_pp','lower_pp','upper_pp'))
    for r in csvs(D/'evaluation_counts.csv'):
        assert r['delta_correct']==r['delta_parsed']=='0'
    for p in ['fixed/report.py','fixed/data.py','fixed/scoring.py','fixed/portable/scoring.py']:
        ast.parse((D/p).read_text())
    from erratum import paragraph
    assert paragraph() in (D/'phase2_report_corrected.md').read_text()
    referenced=re.findall(r'\]\(([^)]+)\)',(D/'audit_report.md').read_text())
    assert all((D/name).is_file() for name in referenced), referenced
    dump('integrity.json',dict(historical_input_sha256=input_digests,phase1_asset_manifest_sha256=sha(asset),verified_old_hashes=True,verified_actual_stop_unknown=3000,paired_rows_checked=len(comp),all_report_links_exist=True,new_training=0,new_forwards=0,new_generations=0,new_downloads=0))
if __name__=='__main__': main()

