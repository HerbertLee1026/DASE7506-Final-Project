"""Produce the archived Phase 4 format from the locked item pairs."""
import csv,datetime,time
from statistics import mean
from common_ext import *
def markdown(headers,items):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(map(str,row))+' |' for row in items])
def report(groups,orders,external,failures,stats,pairs):
    lk,h=locked(); budget=rows(D/'device_budget.jsonl')
    ends=[r for r in budget if r['event']=='end']; assert len(ends)==sum(r['event']=='begin' for r in budget)
    elapsed=sum(r['elapsed_s'] for r in ends)
    logs=rows(D/'events.jsonl');timings=[]
    for split,k in lk['task_order']:
        ev=[r for r in logs if r.get('split')==split and r.get('key')==k]
        br=[r for r in ev if r['event']=='batch'];load=[r for r in ev if r['event']=='load']
        timing=dict(split=split,instance=k,rows=sum(r['n'] for r in br),completed_batches=len(br),loads=len(load),load_s=sum(r['seconds'] for r in load),synchronized_generation_s=sum(r['seconds'] for r in br),task_wall_s=sum(r['seconds'] for r in ev if r['event']=='complete'),peak_allocated_bytes=max([r['peak_allocated_bytes'] for r in br],default=0))
        timings.append(timing)
    table(D/'device_timing.csv',timings)
    expected_unique=len(lk['task_order'])*200
    actual=sum(q['source']=='new_generation' for q in external)
    nold=len(external)-actual
    assert nold==2000 and actual==sum(r['rows'] for r in timings)
    if not failures:assert actual==expected_unique and all(r['completed_batches']==3 for r in timings)
    resources=dict(npu_wall_s=elapsed,npu_hours=elapsed/3600,worker_attempts=len(ends),device_count=1,device_budget_s=1800,peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in timings),expected_model_sample_instances=19,complete_new_instance_evaluations=sum(r['rows']==200 for r in timings),new_predictions=actual,reused_svamp_predictions=nold,unique_svamp_predictions=len(external),scored_predictions_per_column=len(external),new_training_steps=0,download_bytes=0,official_gsm_test_access=0,independent_gsm_holdout_access=0,device_runtime=next(r['env'] for r in logs if r['event']=='runtime'),start_usage=read(D/'preflight.json')['space'],source_sha=lk['source_sha'],lock_sha=h,predictions_sha=sha(D/'svamp_predictions.jsonl.gz'))
    provenance=read(D/'exposure.json')
    def triplet(ds,ref,c):
        records=[r for r in pairs if r['dataset']==ds and r['comparison']=='E6-384 minus '+ref and r['metric']==c]
        byseed={r['seeds']:r for r in records if r['row_type']=='seed'}
        return [byseed.get(str(s)) for s in SEEDS],next((r for r in records if r['row_type']=='seed_mean'),None)
    def fmt(n):return f'{n:+.2f}'
    def nets(rr):
        return ' / '.join(f"{r['net_correct_questions_per_seed']:+.0f}" if r else 'NA' for r in rr)
    def directions(rr):
        vals=[r['net_correct_questions_per_seed'] for r in rr if r]
        if not vals:return '无可比题'
        if all(v>0 for v in vals):return '三个种子均增加' if len(vals)==3 else '已完成种子均增加'
        if all(v<0 for v in vals):return '三个种子均减少' if len(vals)==3 else '已完成种子均减少'
        if all(v==0 for v in vals):return '均持平'
        if all(v>=0 for v in vals):return '含持平，其余增加'
        if all(v<=0 for v in vals):return '含持平，其余减少'
        return '种子间方向不同'
    def interval(r):
        return '['+fmt(r['paired_bootstrap95_lower_pp'])+', '+fmt(r['paired_bootstrap95_upper_pp'])+']'
    def explain(ref):
        parts=[]
        for c in METRICS:
            rs,agg=triplet('SVAMP_new',ref,c)
            if agg:
                parts.append(f"{c} 依次净变化 {nets(rs)} 题，种子等权差 {fmt(agg['delta_pp'])} 个百分点，题号配对 95% 区间 {interval(agg)}，{directions(rs)}")
            else:parts.append(c+' 缺少完整配对')
        return '。'.join(parts)+'。'
    sensitivity=[]
    for ref,cn in [('E0-0','原学生'),('E6-96','短轨迹 OPD'),('E5-384','固定学生轨迹')]:
        a,b=[triplet('SVAMP_new',ref,c)[1] for c in METRICS]
        if not a or not b:continue
        sig=lambda x:'正' if x>0 else '负' if x<0 else '零'
        sensitivity.append(f"相对{cn}，两列均值分别为{sig(a['delta_pp'])}和{sig(b['delta_pp'])}（{fmt(a['delta_pp'])}、{fmt(b['delta_pp'])} pp）")
    first=['# Phase 4｜GSM8K 蒸馏学生在 SVAMP 上的泛化与评分敏感性',
           '**1．E6-384 相对原学生在新 200 题上多答对几道？** '+explain('E0-0'),
           '**2．把 E6 训练回答上限从 96 延长到 384，差值如何？** '+explain('E6-96'),
           '**3．在相同训练长度下，在线轨迹比固定轨迹多答对几道？** '+explain('E5-384'),
           '**更换评分后的结论。** '+'。'.join(sensitivity)+'。两列使用完全相同的回答。题号区间反映给定权重下的样本不确定性，种子波动另列，区间含零时应保留方向的不确定性。',
           '种子顺序均为 42、123、2026。每个种子独立比较相同的 200 道题，共享同一份原学生 E0 预测。正差表示 E6-384 多获判正确。主列 gsm_original 为本项目迁移到 SVAMP 的 GSM8K 评分，explicit 为冻结的明确最终数值评分。',
           '## 配对问题与结果']
    numbers=[]
    for d,label in [('SVAMP_new','SVAMP 新 200'),('SVAMP_seen','SVAMP 已见 200'),('GSM8K','GSM8K 验证 200')]:
        for ref in ['E0-0','E6-96','E5-384','E2-0']:
            for c in METRICS:
                rr,a=triplet(d,ref,c)
                if not a:continue
                numbers.append([label,'E6-384 − '+ref,c,nets(rr),fmt(a['delta_pp']),f"{a['seed_sample_sd_pp']:.2f}" if a['seed_n']>1 else 'NA',interval(a)])
    first+= [markdown(['题集','比较','评分','三个种子净题数','平均差 pp','种子 SD pp','题号配对 95% 区间 pp'],numbers),
             '每个题集按自己的题号配对。选定三个种子后，在每个题号先平均训练种子间的配对差，再对 200 个题号共同有放回抽样 4,000 次，随机种子 731908，取 2.5% 和 97.5% 分位数。每个种子的独对、输、平及区间见配对表。旧 200 题已见，仅作描述和复核。']
    scoretab=[]
    for d in ['SVAMP_new','SVAMP_seen','GSM8K']:
        for k in MODELS+([] if d=='SVAMP_new' else [f'E5-96-{s}' for s in SEEDS]):
            cs=[next(r for r in stats if r['dataset']==d and r['instance']==k and r['row_type']=='instance' and r['metric']==c) for c in METRICS]
            scoretab.append([d,k,*[f"{r['correct']} / {r['parsed']}" for r in cs],cs[0]['observed_items'],cs[0]['hit_cap'],cs[0]['original_wrong_explicit_right'],cs[0]['original_right_explicit_wrong']])
    first+=['## 原学生、蒸馏模型与 SFT 参照',
            '各评分列为「正确数 / 解析数」，两项全体分母见“回答数”。个别未解析回答的数学正确性不由该标记决定。E2-0 为真实答案 SFT，0 表示不适用训练生成上限。未解析记录保留在准确率分母中。',
            markdown(['题集','实例','gsm_original 正确 / 解析','explicit 正确 / 解析','回答数','达到 512','gsm 错→explicit 对','gsm 对→explicit 错'],scoretab)]
    new=[q for q in external if q['split']=='new']
    diffs=[]
    for q in new:
        g=q['scores']['gsm_original'];e=q['scores']['explicit']
        if g['correct']==e['correct']:continue
        diffs.append(dict(instance=q['instance'],id=q['id'],gold=q['answer'],gsm_value=g['value'],gsm_correct=g['correct'],explicit_fragment=e.get('fragment'),explicit_value=e['value'],explicit_correct=e['correct'],explicit_reason=e.get('reason'),tail=q['text'][-240:]))
    with (D/'scorer_disagreements_new.csv').open('w',newline='') as f:
        fields=['instance','id','gold','gsm_value','gsm_correct','explicit_fragment','explicit_value','explicit_correct','explicit_reason','tail'];w=csv.DictWriter(f,fields);w.writeheader();w.writerows(diffs)
    flip=sum(r['explicit_correct'] for r in diffs)
    first+=['## 同文本评分差异',
            f'新题 {len(new):,} 份回答中，主评分错转明确数值对 {flip} 份，主评分对转明确数值错 {len(diffs)-flip} 份。以下按预定文件顺序各取首个不同方向的例子，展示评分器实际行为。']
    for flag in [True,False]:
        x=next((r for r in diffs if r['explicit_correct']==flag),None)
        if x:first.append(f"题号 {x['id']}，{x['instance']}，金标 {x['gold']}。主评分提取 {x['gsm_value']!r}，得分 {int(x['gsm_correct'])}。explicit 提取 {x['explicit_fragment']!r}，得分 {int(x['explicit_correct'])}，弃权原因 {x['explicit_reason'] or '无'}。")
    old=read(D/'historical_reconciliation.json')
    first+=['## 样本与协议',
            f"在新推理前已从旧原文复核 E6-96 对 E0。已见组原始评分三个净题数 {old['gsm_original']['net_correct_by_seed']}，等权差 +4.33 pp，explicit 三个净题数 {old['explicit']['net_correct_by_seed']}，等权差 −1.00 pp。复用已见组原有 2,000 条，新增六个 384 适配器各 200 条。新题对 E0 一次及四个训练组各三个种子完整评估，两个评分器共享每次生成。",
            f"本地 SVAMP.json 共 {provenance['raw_population']} 条。按原协议做完整 Body + Question 的 NFKC、casefold、空白归并，按完整题面去重并排除项目 GSM8K 训练 1,000 题的精确重叠，得到 {provenance['base_eligible']} 条。历史 200 题加上记录中其他使用题号 {len(provenance['other_used_ids'])} 个均先排除。剩余 {len(provenance['candidate_ids'])} 个候选按字符串 ID 稳定排序，random.Random(42).sample 无放回固定抽取 200 题并保留抽样顺序。两个 SVAMP 样本在 ID 和规范化完整题面上均无重叠。",
            '独立性限定于本项目可追溯的使用记录。核对旧预测、压缩交接包、评分勘误案例、项目报告和相关计划与脚本。近义改写、项目外或未留痕的开发使用及预训练暴露未知。新 200 题只执行一次锁定评估，全程未据其得分更改模型、题目或规则。本轮没有打开 GSM8K 官方测试或独立封存集。',
            '模型输入仅为 Body.strip() + 换行 + Question.strip()，系统消息使用原指令。沿用原 chat template、0-shot、BF16 eager、左填充、贪心、每题上限 512 个新增 token、首个 EOS、分批 96+96+8。每个适配器从干净本地基座离线加载，核对激活 default、未合并、键集合及权重张量一致。金标 Answer 用 Decimal 规范化并加上 #### 标记，预测端不做同类规范化。explicit 沿用冻结的精确数值、冲突与未解析规则。',
            '## 来源、预算和复现',
            f"SVAMP 本地数据 SHA-256 为 {lk['source_sha']}，原 Phase 4 锁 {lk['old_lock']}，3A 锁 {PARENT}，本次锁 {h}。本轮下载 0 字节、训练 0 步。设备总用时 {elapsed:.2f} 秒（{elapsed/3600:.4f} NPU·小时），含启动、加载与释放，按进程墙钟计。分批耗时在设备同步后记录。累计完成 {resources['complete_new_instance_evaluations']}/19 个新模型×题集评估，生成 {actual:,} 条新回答，复用 {nold:,} 条。峰值已分配设备显存 {resources['peak_allocated_bytes']/2**30:.2f} GiB。数据与评分异常或缺批见 failures.csv。",
            '[逐题压缩预测](svamp_predictions.jsonl.gz) · [原格式结果表](phase4_results.csv) · [配对表](paired_comparisons.csv) · [独对题号](paired_question_ids.jsonl.gz) · [新样本评分分歧](scorer_disagreements_new.csv) · [单卡耗时](device_timing.csv) · [预算账本](device_budget.jsonl)',
            '[冻结计划](plan.yaml) · [协议锁](lock.json) · [两组题号和顺序](sample.json) · [候选与既有使用证据](exposure.json) · [权重清单](models.json) · [资源及预测哈希](resources.json) · [复算命令](README.md) · [失败与跳过](failures.csv)']
    resources['end_usage']=usage()
    dump(D/'resources.json',resources)
    (D/'phase4_generalization_report.md').write_text('\n\n'.join(first)+'\n')
    resources['end_usage']=usage()
    dump(D/'resources.json',resources)
    guard()

