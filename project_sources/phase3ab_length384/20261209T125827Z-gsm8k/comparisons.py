from collections import Counter
import statistics
import numpy as np
from audit import COL, SEEDS, H, D, csvs, table, packed

def compute(ids, marks):
    references=('E0','E6-96','E5-384')
    refstats={(r['comparison'],r['seed'],r['metric']):r for r in csvs(H/'paired_comparisons.csv')}
    indices=np.random.default_rng(731908).integers(len(ids),size=(4000,len(ids)))
    pairs=[]; details=[]; attribution=[]; changes=[]

    def result(ref,seed,col,deltas,left,right,w,l,t,winids,lossids,sd=''):
        refrow=refstats['E6-384 minus '+ref,str(seed),col]
        low,high=np.quantile(100*deltas[indices].mean(axis=1),[.025,.975])
        pp=100*deltas.mean()
        for field,v in [('delta_pp',pp),('ci_low_pp',low),('ci_high_pp',high),('wins',w),('losses',l),('ties',t)]:
            assert np.isclose(float(refrow[field]),v), (ref,seed,col,field,v,refrow[field])
        return dict(reference=ref,seed=seed,column=col,n_questions=len(ids),left_correct=left,right_correct=right,
                    net_correct=left-right,left_only=w,right_only=l,ties=t,wlt_denominator=w+l+t,
                    delta_pp=pp,ci_low_pp=low,ci_high_pp=high,seed_sample_sd_pp=sd,
                    left_only_ids=packed(winids) if winids is not None else '',right_only_ids=packed(lossids) if lossids is not None else '')
    for ref in references:
        arrays={c:[] for c in COL}
        for seed in SEEDS:
            a=marks[f'E6-384-{seed}']
            b=marks['E0-0-42' if ref=='E0' else f'{ref}-{seed}']
            bycol={}
            for col in COL:
                x=np.array([int(a[i][col]['correct']) for i in ids])
                y=np.array([int(b[i][col]['correct']) for i in ids])
                diff=x-y; bycol[col]=diff; arrays[col].append((x,y))
                winids=[i for i,d in zip(ids,diff) if d==1]
                lossids=[i for i,d in zip(ids,diff) if d==-1]
                pairs.append(result(ref,seed,col,diff,int(x.sum()),int(y.sum()),len(winids),len(lossids),200-len(winids)-len(lossids),winids,lossids))
            counts=Counter(); affected=[]
            for j,i in enumerate(ids):
                g=int(bycol['gsm_original'][j]); e=int(bycol['explicit'][j])
                l=a[i]; r=b[i]
                both_exp=all(t['explicit']['correct'] for t in (l,r))
                both_gsm=all(t['gsm_original']['correct'] for t in (l,r))
                if both_exp and g: assert l['explicit']['value']==r['explicit']['value']
                why='两份回答均由明确数值规则提取到金标，主评分判定不同' if g and both_exp else (
                    '两份回答均按首标记判对，明确数值规则判定不同' if e and both_gsm else (
                    '两规则保留相同配对方向' if g==e else '提取与得分变化可核查，语义原因无法自动判定'))
                row=dict(reference=ref,seed=seed,row=i,left_instance=f'E6-384-{seed}',right_instance='E0-0-42' if ref=='E0' else f'{ref}-{seed}',gold=l['gsm_original']['reference'])
                for side,obj in [('left',l),('right',r)]:
                    for col in ('gsm_original','explicit'):
                        row.update({side+'_'+col+'_'+k:obj[col][k] for k in ('correct','value','fragment')})
                row.update(gsm_net=g,explicit_net=e,change=e-g,evidence=why)
                details.append(row)
                if g!=e: changes.append(row); affected.append(i)
                counts['gsm_win']+=g==1;counts['gsm_loss']+=g==-1
                counts['gsm_win_both_explicit_correct']+=g==1 and both_exp
                counts['gsm_loss_both_explicit_correct']+=g==-1 and both_exp
                counts['gsm_win_explicit_win']+=g==e==1
                counts['gsm_win_explicit_loss']+=g==1 and e==-1
                counts['gsm_win_both_explicit_wrong']+=g==1 and not l['explicit']['correct'] and not r['explicit']['correct']
                counts['explicit_win']+=e==1; counts['explicit_loss']+=e==-1
            attribution.append(dict(reference=ref,seed=seed,**counts,score_sensitive_ids=packed(affected),
                                    affected_n=len(affected),net_change=int(sum(bycol['explicit']-bycol['gsm_original']))))
        for col in COL:
            x=np.stack([v[0] for v in arrays[col]]); y=np.stack([v[1] for v in arrays[col]])
            delta=x-y
            pairs.append(result(ref,'mean',col,delta.mean(axis=0),x.sum(axis=1).mean(),y.sum(axis=1).mean(),
                                int((delta>0).sum()),int((delta<0).sum()),int((delta==0).sum()),None,None,
                                statistics.stdev(100*delta.mean(axis=1))))
    table('paired_comparisons.csv',pairs)
    table('paired_questions.csv',details)
    table('score_sensitive_questions.csv',changes)
    table('format_attribution.csv',attribution)

