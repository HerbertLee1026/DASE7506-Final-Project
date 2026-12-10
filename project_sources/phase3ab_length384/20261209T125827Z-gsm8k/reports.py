"""Render audit reports from independently reconciled CPU results."""
from audit import COL,D,LOCK,SEEDS,csvs,lines,table

def md(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(map(str,r))+' |' for r in rows])

def sums(rows,cols):
    return [sum(int(r[c]) for r in rows) for c in cols]

def render():
    summ=csvs(D/'summary.csv'); pairs=csvs(D/'paired_comparisons.csv')
    counts=csvs(D/'scorer_counts.csv'); roll=csvs(D/'training_counts.csv')
    attrib=csvs(D/'format_attribution.csv'); models=csvs(D/'model_checks.csv')
    diffs=csvs(D/'scorer_disagreements.csv')
    def focus(r):return r['instance'].rsplit('-',1)[0] in ('E0-0','E6-96','E6-384','E5-384')
    refs=('E0','E6-96','E5-384')
    keys=('gsm_original','explicit')
    mainrows=[]
    for ref in refs:
        for col in keys:
            select=[r for r in pairs if r['reference']==ref and r['column']==col]
            r=next(r for r in select if r['seed']=='mean')
            net=' / '.join(f"{int(float(z['net_correct'])):+}" for z in select if z['seed']!='mean')
            mainrows.append([ref,col,net,f"{float(r['left_correct']):.2f} / {float(r['right_correct']):.2f}",f"{float(r['delta_pp']):+.2f}",f"[{float(r['ci_low_pp']):+.2f}, {float(r['ci_high_pp']):+.2f}]",f"{float(r['seed_sample_sd_pp']):.2f}"])
    comp=md(['参照','评分','42 / 123 / 2026 各净增题数','E6 / 参照平均正确数（各 /200）','平均差 pp','题号配对 95% 区间 pp','跨种子样本 SD pp'],mainrows)
    stats=md(['参照','种子','评分','E6 正确/200','参照正确/200','E6 独对','参照独对','平','净增','差与 95% 区间（pp）'],
             [[r[k] for k in ['reference','seed','column','left_correct','right_correct','left_only','right_only','ties','net_correct']]+[f"{float(r['delta_pp']):+.2f} [{float(r['ci_low_pp']):+.2f}, {float(r['ci_high_pp']):+.2f}]"] for r in pairs if r['seed']!='mean' and r['column'] in keys])
    lookup={(r['instance'],r['column']):r for r in summ}
    ordered=sorted(models,key=lambda r:(int(r['instance'][1]),int(r['instance'].split('-')[1]),SEEDS.index(int(r['instance'].split('-')[2]))))
    scoreboard=md(['实例','历史 strict 正确 / 解析','gsm_original 正确 / 解析','explicit 正确 / 解析'],
                  [[v['instance']]+[lookup[v['instance'],c]['correct']+' / '+lookup[v['instance'],c]['parsed'] for c in COL] for v in ordered])
    report_a=['# Phase 3A｜384-token OPD 的评估协议与基线复核',
              '在同一组 200 道 GSM8K 验证题上，E6-384 相对原学生的方向取决于评分规则。与 E6-96 相比，两列均改善。与 E5-384 相比，三个种子没有显示一致的在线轨迹额外收益。',
              comp,'E0 只有一组 200 题回答，三个种子共享。各训练实例全体分母均为 200，包含未解析回答。区间对已训练模型按验证题号做配对重采样。种子间离散度用单独的样本 SD 表示。',
              '## 协议、身份与逐题对账',
              f'已核对审计 20261207T123632Z-gsm8k 的原 3A 协议锁 {LOCK}。沿用锁内指令和 chat template、0-shot、BF16 eager、左填充、贪心、512 新增 token 上限。批布局依次为 96、96、8 道题。每题从本地 tokenizer 重建角色输入、输入宽度和左垫数，核对题号、顺序、原始金标、EOS/PAD、EOS 后无剩余 token，再从新增 IDs 解码、定位提取范围并评分。EOS 结束与达到长度上限分别记录。',
              '两个基座均重新核对权重文件哈希和本地 revision。15 个 LoRA 均定位到 step 125，rank 8、alpha 16，目标为 q_proj/v_proj。E0/E1 无适配器。旧模型的激活状态来自原 3A 加载记录，新模型的 default 激活、未合并状态来自同版本运行入口的断言和六份干净重载凭据。这些记录对应原生成时刻，本轮仅使用 CPU。',
              '历史 strict 调用 opd.data.answer。gsm_original 调用原 3A 锁内 GSM8K 首标记字符串比较，来源提交为 3101c7d5072418e28b9008a6636bde82a006892c。explicit 使用锁内 scoring.py 的明确数值与冲突规则。输入清单列出各实现、基座、tokenizer、模板配置和预测文件 SHA-256。E6 评分审计发现的 boxed 边界及 Decimal 规范化问题保留为已知局限，所有列均沿用冻结版本。',
              '历史来源的 11 个实例共 2,200 条，复用原 3A 的 new_validation，并逐题核对旧 Phase 2 的原始 token、文本和 strict 判定。新六个实例共 1,200 条，逐题核对 step 125 重载预测、模型哈希与保存分数。17 个实例共 3,400 条，10,200 个“回答 × 评分器”判定均一致。缺失、错位、同源文本变化及评分对账差异均为 0。历史与复跑副本只计一次。',
              '## 各实例成绩及可提取性','每格为正确数 / 可解析数，两项全体分母均为 200。E0、E1、E2 标签中的 0 表示不适用训练生成上限。E2 是监督微调参照。条件正确率及完整性见 summary.csv。',scoreboard,
              '## 同题配对结果',stats,
              'NumPy default_rng(731908)，对 200 个验证行号有放回抽样 4,000 次，取 2.5% 和 97.5% 分位点。种子均值先对每题的种子差取等权平均，再共同重采样题号。各个种子的独对与平局分母为 200，CSV 均值行的独对、平局为累计计数，分母 600。与新 Phase 2 相应净差、独对计数及区间逐项核对一致。',
              '[原协议锁](protocol.lock.yaml) · [原格式汇总](summary.csv) · [逐题对账](validation_by_question.csv) · [配对区间和独对题号](paired_comparisons.csv) · [权重和加载记录](model_checks.csv) · [输入哈希](input_hashes.csv) · [数据核对失败表](failures.csv) · [脚本执行记录](execution_events.csv)',
              '本轮训练 0 步、模型推理 0 次、下载 0 次。官方测试与独立封存集仍封存。在本目录执行 bash reproduce.sh 可离线复算。']
    (D/'phase3a_report.md').write_text('\n\n'.join(report_a)+'\n')
    fcounts=[r for r in counts if focus(r)]
    ckeys=('n','both_right','gsm_only','explicit_only','both_wrong','gsm_unparsed','explicit_unparsed','both_unparsed','missing')
    ct=sums(fcounts,ckeys)
    matrix=md(['实例','回答数','两列都对','仅 gsm 对','仅 explicit 对','两列都错','gsm 未提取','explicit 未提取','均未提取','缺失'],
              [[r['instance']]+[r[k] for k in ckeys] for r in fcounts]+[['核心合计']+ct])
    tcols=('n','hit_cap','historical_parsed','gsm_original_parsed','explicit_parsed','explicit_correct','prefix96_parsed','prefix96_correct','gained_parse_after96','lost_parse_after96')
    tr=[]
    for method in ('E6','E5'):
        for cap in ('96','384'):
            group=[x for x in roll if x['method']==method and x['training_cap']==cap]
            tr.append([method+'-'+cap]+sums(group,tcols))
    training=md(['训练组','轨迹','达到上限','strict 提取','gsm 提取','explicit 提取','explicit 对','同轨迹前96提取','前96对','96后新增提取','96后失去提取'],tr)
    atr=[]
    for ref in refs:
        group=[x for x in attrib if x['reference']==ref]
        atr.append([ref]+sums(group,['gsm_win','gsm_win_explicit_win','gsm_win_both_explicit_correct','gsm_win_both_explicit_wrong','gsm_win_explicit_loss','affected_n','net_change']))
    attribution=md(['参照','主评分 E6 独对','explicit 仍独对','explicit 双方对','explicit 双方错','explicit 仅参照对','更换评分改变配对差的题次','净题次变化（explicit−gsm）'],atr)
    gains=[x.copy() for x in csvs(D/'paired_questions.csv') if x['reference']=='E6-96' and x['gsm_net']=='1']
    for r in gains:
        if r['explicit_net']=='1' and not r['right_explicit_value'] and not r['right_gsm_original_value']:
            note='两规则均保留新增正确；旧回答两列均未提取，语义未知'
        elif r['explicit_net']=='1' and r['right_explicit_value']:
            note='旧模型明确提取到异于金标的数值，新模型明确提取到金标'
        elif r['left_explicit_correct']==r['right_explicit_correct']=='True':
            note='两者明确数值均对，标记或字符串提取导致主评分独对'
        else:
            note='其他评分去向，按提取片段核对'
        r['interpretation']=note
    assert len(gains)==80
    unknown=sum(r['interpretation'].endswith('语义未知') for r in gains)
    different=sum(r['interpretation'].startswith('旧模型明确提取') for r in gains)
    assert unknown+different==65
    table('length_gain_cases.csv',gains)
    example=next(x for x in csvs(D/'paired_questions.csv') if x['reference']=='E6-96' and x['seed']=='42' and x['row']=='3081')
    train_example=next(x for x in lines(D/'training_evidence.jsonl.gz') if x['instance']=='E6-384-42' and x['prefix96_value'] is None and x['explicit_correct'] and x['explicit_fragment'] and len(x['explicit_fragment'])<45)
    historical=next(x for x in diffs if x['instance']=='E6-96-42' and x['row']=='1101')
    core_diffs=sum(focus(r) for r in diffs)
    assert core_diffs==ct[2]+ct[3]
    f4=csvs(D/'phase4_handoff.csv'); matched=sum(r['in_prior_svamp_weight_manifest']=='True' for r in f4)
    report_b=['# Phase 3B｜384-token 训练长度与评分分歧复核',
              '**训练回答更常出现可提取的明确结论。** E6 的每组 3,000 条训练轨迹中，explicit 可提取数从 46 增至 982，提取且匹配金标的数从 27 增至 426。其余回答的语义完成状态仍未知。',
              '**验证收益取决于参照。** 延长 E6 相对 96 的平均差在主评分为 +10.83 pp，在明确数值评分为 +7.00 pp。相对原学生分别为 +16.50、−7.50 pp，相对同长度固定轨迹分别为 −0.50、−0.33 pp。详见 [3A 的逐种子独对题数和配对区间](phase3a_report.md)。',
              '**格式可以解释部分新增正确。** 在三个种子共 600 个同题比较中，E6-384 相对 E6-96 有 80 个主评分独对题次。其中 65 个换用 explicit 后仍为 E6-384 独对，11 个两边均提取到正确最终数值。单独换用 explicit 无法消除大部分主评分独对。由于旧回答有较多两列都未解析，现有证据不能判定全部新增正确是否主要来自格式。同一题跨种子分别计数。',
              '## 训练回答长度与明确结论',training,
              '前 96 与完整文本由同一条训练轨迹的有效新增 IDs 解码。E6-384 的前 96 有 95 条可提取，延伸部分使 888 条从未提取变为可提取，1 条失去提取。完整 E6-96 与 E6-384 来自各自训练过程，组间差异包含后续策略更新效应。E5 使用固定学生轨迹。训练的逐 token 损失保留所有这些轨迹。',
              f"训练例为 {train_example['instance']}，题号 {train_example['row']}，更新步 {train_example['step']}。同一回答前 96 tokens 无 explicit 提取，完整 {train_example['n_tokens']} tokens 提取到 {train_example['explicit_fragment']!r}，匹配金标。逐条证据给出轨迹源文件、更新步、片段位置和提取值。",
              '## 同一份验证原文上的评分分歧',matrix,
              f'核心范围覆盖 10 个实例、2,000 条回答，共 {core_diffs} 条判分不同。计入 E1、E2 和 E5-96 参照，完整范围有 17 个实例、3,400 条回答、{len(diffs)} 条评分分歧。两列都错保留自动得分。均未提取的回答语义结果未知。',
              '## 哪些题造成比较结论变化',attribution,
              f'仍是 E6-384 独对的 65 个题次中，{different} 个旧回答明确提取到与金标不同的数值，新回答明确提取到金标。例如种子 123、题号 3735 的两个标记分别为 #### 29 和 #### 31，金标为 31。另 {unknown} 个旧回答两列均未提取，无法从自动判定确认其数学答案。其余 4 个主评分独对题次换列后有 3 个双方都错、1 个仅旧模型对。[80 个新增正确题次及两端提取片段](length_gain_cases.csv)。',

              '前四种独对去向互斥，加总等于主评分 E6 独对数。表尾覆盖所有题次，含参照独对和平局。先对每道题计算 E6 得分减参照得分，再比较两种评分的差，单题变化可能为 ±1 或 ±2。[全部变化题号及两端片段](score_sensitive_questions.csv) · [逐种子题号列表](format_attribution.csv)。',
              f"种子 42、题号 3081，金标 {example['gold']}。E6-96 的原始提取为 {example['right_gsm_original_fragment']!r}，E6-384 为 {example['left_gsm_original_fragment']!r}，explicit 分别提取 {example['right_explicit_value']} 和 {example['left_explicit_value']}。该项主评分新增正确可以直接追到字符串格式。",
              f"原学生题号 4097 给出 boxed 110，匹配金标，首标记规则未提取。反向案例为 E6-96 种子 42、题号 1101，首个标记所得 {historical['gsm_original_fragment']!r} 匹配金标，答案行后又有文字，explicit 记录 {historical['explicit_reason']}。分歧表含完整解码字符串中从零开始、右端不含的 Unicode 字符位置。冲突、过程数字或指代不清的语义判断保持未知。",
              '## 证据边界与 Phase 4 交接',
              '旧 60 个唯一盲 ID 的原文、双人表、裁决模板、分发包和私有映射已按字节归档并核对 SHA。私有映射限协调人使用。本轮没有征集回表，人工判定计数为 0。本报告衡量冻结规则在同一原文上的可复核行为。',
              f'3A/3B 离线核对通过，已交接 Phase 4。既有 SVAMP 权重清单所含六个新 384 最终权重为 {matched}/6。该清单对应旧实验；本轮能交接的是开发验证结果及新权重哈希。384 组的跨数据集表现和独立确认仍待对应评估。',
              '[核心 164 条分歧与提取位置](scorer_disagreements_core.csv) · [含参照的全部评分分歧](scorer_disagreements.csv) · [全部实例四格计数](scorer_counts.csv) · [逐种子训练计数](training_counts.csv) · [逐条训练证据](training_evidence.jsonl.gz) · [逐题对账](validation_by_question.csv) · [完整配对题号](paired_questions.csv) · [旧盲包归档](blind_archive/) · [Phase 4 权重交接](phase4_handoff.csv) · [数据核对失败表](failures.csv)']
    (D/'phase3b_report.md').write_text('\n\n'.join(report_b)+'\n')

