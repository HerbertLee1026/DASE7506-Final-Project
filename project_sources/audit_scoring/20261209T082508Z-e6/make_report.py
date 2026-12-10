from paths import *
from statistics import mean
from fractions import Fraction
from erratum import paragraph

def main():
    records=list(jsrows(D/'training_rows.jsonl.gz'));counts=csvs(D/'seed_counts.csv')
    strata=csvs(D/'parse_strata.csv'); dif=list(jsrows(D/'training_disagreements.jsonl'))
    pairs=csvs(D/'evaluation_pairs.csv');tests=get(D/'test_before.json');after=get(D/'test_after.json')
    assert len(records)==len({r['trajectory_id'] for r in records})==3000 and len(dif)==23 and len(tests)==len(after)==23
    assert all(float(p['change_pp'])==0 for p in pairs) and not list(jsrows(D/'fix_differences.jsonl'))
    assert all(r['pass_definition'] and r['strict_exact_numeric_intent'] for r in after)
    tail=[r for r in records if r['derived_stop']=='eos_at_limit']
    table('eos_at_96.csv',[{k:r[k] for k in ['trajectory_id','seed','step','gsm_train_row','source','line_1based','slot_1based','eos_id','eos_position_1based','actual_stop_reason','derived_stop']} for r in tail])
    shares=[]
    for num in ['hit_96','strict_parsed','length_only','hit_and_parsed']:
        pooled=Fraction(int(counts[-1][num]),int(counts[-1]['raw_rows']))
        eq=mean([Fraction(int(r[num]),int(r['raw_rows'])) for r in counts[:-1]])
        shares.append(dict(metric=num,numerator=counts[-1][num],denominator=counts[-1]['raw_rows'],pooled_fraction=str(pooled),pooled_pct=float(100*pooled),seed_equal_fraction=str(eq),seed_equal_pct=float(100*eq)))
    table('ratios.csv',shares)
    with (D/'failure_replays.jsonl').open('w') as f:
        for r in tests:
            if not r['pass_definition'] or not r['strict_exact_numeric_intent']:lineout(f,r)
        for r in get(D/'svamp_examples.json'):lineout(f,r)
    from transformers.generation.utils import GenerationMixin
    from transformers.generation.stopping_criteria import MaxLengthCriteria,EosTokenCriteria
    import inspect,importlib.metadata
    criteria=[]
    for method in [GenerationMixin._get_stopping_criteria,GenerationMixin._sample,MaxLengthCriteria.__call__,EosTokenCriteria.__call__]:
        p=Path(inspect.getsourcefile(method));ss,line=inspect.getsourcelines(method)
        criteria.append(dict(file=str(p),sha256=sha(p),symbol=method.__qualname__,start_line=line,selected_lines={str(i):s.strip() for i,s in enumerate(ss,line) if any(k in s for k in ['Criteria(','unfinished_sequences &','cur_len >=','is_done =','next_tokens = next_tokens * unfinished_sequences'])}))
    dump('stopping_sources.json',dict(transformers=importlib.metadata.version('transformers'),eos_id=[151645,151643],pad_id=151643,sources=criteria))
    t=['# 离线审计｜E6 训练轨迹长度、答案解析与评分实现','',
       '1. **94.3% 可以复现。** 三个正式运行的 token IDs 共给出 **2,830/3,000** 条恰达 96 个新增 token，即 94.3333…%。其中 **9 条在第 96 位产生 EOS**。',
       '2. **0.77% 的确切分子分母是 23/3,000。** 种子 42、123、2026 分别实际解析出 8、5、10 条。23 条中 15 条与金标相同，7 条达到 96。',
       '3. **发现评分实现边界错误。** explicit 会接受部分带冲突、外部运算符或过程标志的 boxed 表达。历史 strict 的十进制字符串比较可误判负零和超长整数。8 个合成反例先在旧代码复现，随后在版本化修正上通过。对上游 GSM8K 字符串评分和 SVAMP 金标转换，所测范围内未发现实现错误。',
       '4. **方向六主结论保持。** 重评 3,000 条 E6 训练轨迹、3,400 条唯一 GSM8K 验证回答和 2,000 条 SVAMP 回答，实际提取值或判定变化为 0。SVAMP 的 E6−E0 仍为主评分 +4.33 pp、明确数值评分 −1.00 pp；后者的题号配对区间包含零。','',
       '## 两个百分比的分子和分母','',
       '| 种子 | 物理 JSONL 行 | 原始轨迹数（展开） | 唯一轨迹 | 达到 96 | 确认仅因长度停止¹ | 第 96 位 EOS | strict 解析成功 | 达到 96 且 strict 解析成功 | strict 匹配金标 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in counts:
        keys=['seed','physical_lines','raw_rows','unique_trajectories','hit_96','length_only','eos_at_96','strict_parsed','hit_and_parsed','strict_correct']
        t.append('| '+' | '.join(r[k].replace('all','合计') for k in keys)+' |')
    t+=['','¹ 每个物理行保存一个 8 题微批，未保存逐条 finish reason。3,000 条的 §actual_stop_reason§ 全填 §unknown§，直接记录的长度停止事件数为 0。表内“确认仅因长度停止”由采样配置、停止条件及完整有效 ID 串唯一推出，即达到上限且无 EOS。另有 170 条提前遇 EOS，9 条同时满足 EOS 和上限，不能分配唯一触发原因。逐条推导另存 §derived_stop§。[9 条同位轨迹及源行](eos_at_96.csv) · [停止条件源码定位](stopping_sources.json)','',
       '三种子触顶率为 94.2%、95.0%、93.8%，strict 解析率为 0.8%、0.5%、1.0%。各组分母均为 1,000，总体计数比与种子比例等权均值相等。最终显示沿用 Python 固定小数格式：触顶率保留一位，解析率保留两位。没有从显示值反推整数。长度单独触发的比例为 2,821/3,000，约 94.03%。[逐种子计数](seed_counts.csv) · [精确分数与等权均值](ratios.csv)','',
       '## 运行、文件和版本','',
       '- 94.3% 来自 §phase2/report.py§ 的 gen 段。报告从验证指标行的 model_run 指针找到各自的**训练目录**，展开 §steps.jsonl:lengths§，逐种子计算 length==96 的比例后取均值。验证预测未进入分母。',
       '- 0.77% 来自 §phase2/analysis.py:206 rollout_audit§。入口读取训练 §contexts.jsonl:tokens§，按轨迹文件哈希复用重复来源，调用本地 tokenizer 的 batch_decode(skip_special_tokens=True) 及 §opd.data.answer§，用 is not None 计数，写 §products/rollout_summary.csv§。§report.py§ 随后对 E6 求 Σparsed/Σn。上述两条路径的运行 ID、每条长度、解析数和最终显示均一致，没有发现产生统计差异的环节。',
       '- 实际筛选为 phase=2、stage=train、method=E6、status=passed、指定三个种子和最终步 125。每个轨迹 ID 由运行 ID、更新步、GSM8K train 零起始题号构成，另存原文件、1 起始行号与槽号。检查了题目访问顺序、每批训练步、策略版本、有效 token 合计、训练验证互斥和三个轨迹文件 SHA。未计入 pilot、验证/测试预测、诊断重放或重复副本；同一题跨种子的轨迹各计一次。',
       '- 实际生成路径为 §engine.draw → opd.model.generate§，按左填充输入张量宽度切下新增 token，§through_eos§ 保留首个 EOS 及之前的 token，再写 contexts 和训练日志。逐条核对 EOS 后 token 为零，重建的 prompt 长度与 steps 一致。EOS ID 为 151645 与 151643；后者也是 PAD，实际没有轨迹以它结尾。未保存完整的生成批张量，无法直接回放切片前的 padding。训练原始记录只存 token IDs；逐条解码和原 batch_decode 设置复算的文本完全一致。',
       '- §engine.grade§ 对新增文本和同题原始 gold 分别调用严格末行规则，无效 gold 将触发异常；预测缺失仍保留在全体分母。3A 的 §scoring.score§ 调用冻结的原始 GSM8K 提取及字符串比较，explicit 通过单参数函数得到精确有理数再比较。Phase 4 的 §grading.evaluate§ 仅对 SVAMP 金标作十进制规范化。对零值、题号、分母、双份历史记录与汇总表的核查未发现实测计数错误。','',
       '| 种子 | 训练运行 ID | Phase 2 Git |','|---|---|---|']
    for r in csvs(H/'all_experiments.csv'):
        if (r['phase'],r['stage'],r['method'],r['status'])==('2','train','E6','passed'):t.append(f"| {r['seed']} | {r['id']} | {r['git']} |")
    t+=['','三次训练的 Phase 1 核心源码均为 §8c0396971e0ab7ac58a18b1c61950e5dac38ed2b§。Phase 2 最终快照 §7faf1a53abb5110f51b8aabc618ea219ea7df1be§ 的报告、报告模板及分析脚本与现存文件逐字节相同。最终构建日志没有单独记录其进程的 Git SHA，版本证据来自快照 blob、最终日志、文件哈希与独立复算。种子 42 的 common.py 后续加过运行复用校验；对应版本的拆分及题序函数已比对。[输入路径与 SHA](inputs.csv) · [各运行源码 blob、SHA 与差异](source_versions.json)','',
       '## 格式能解释多少','',
       '| 长度 | 两者均解析 | 仅 strict | 仅 explicit | 均未解析 | strict 匹配金标 / 全部 | explicit 匹配金标 / 全部 |','|---|---:|---:|---:|---:|---:|---:|']
    for label,cap in [('达到 96','True'),('未达 96','False')]:
        g={r['category']:r for r in strata if r['seed']=='all' and r['hit_96']==cap}
        total=sum(int(r['n']) for r in g.values())
        v=[label]+[g[k]['n'] for k in ['both','strict_only','explicit_only','neither']]+[f"{sum(int(r[k]) for r in g.values())}/{total}" for k in ['strict_correct','explicit_correct']]
        t.append('| '+' | '.join(v)+' |')
    t+=['','历史 strict 共解析 23 条，其中 15 条匹配金标；冻结 explicit 共解析 46 条，其中 27 条匹配金标。额外识别的 23 条中，12 条匹配、11 条不匹配。两者都未解析的 2,954 条，语义完成状态仍未知。对于 2,830 条触顶记录，7 条 strict 已可解析，另有 2 条仅 explicit 可解析且都匹配金标。“触顶且无 EOS”和“触顶且均未解析”碰巧同为 2,821 条，两组交集为 2,815 条，各有 6 条仅属于自身。','',
       '| 轨迹 ID | 新增 token | explicit 原始片段 | 字符区间 [起,止) | 提取值 / 金标 |','|---|---:|---|---|---|']
    for i in [3097,2134,278,3763]:
        r=next(r for r in dif if r['seed']==42 and r['gsm_train_row']==i);e=r['scores']['explicit']
        t.append(f"| {r['trajectory_id']} | {r['new_tokens']} | §{e['fragment'].strip()}§ | {e['span']} | {e['value']} / {e['reference']} |")
    t+=['','这四条的 strict 提取均为空。原文末尾可按字符区间定位。完整新增文本、原始 token IDs、提取位置、比较值、完整金标及布尔判定保存在同一条记录。[全部 3,000 条](training_rows.jsonl.gz) · [全部 23 条规则分歧](training_disagreements.jsonl) · [逐种子分层及金标匹配数](parse_strata.csv)','',
       '## 评分器实现与规则局限','',
       '- **实现缺陷，explicit。** 旧代码遇到 boxed 字段后跳过余下字段。在 §Answer: \\boxed{8} or 13§ 后另起一行写 §#### 8§，旧版取 8 并判对，漏掉前一字段的冲突。§Final answer: -\\boxed{8}§ 对金标 8 也会判对。§explicit_fix1§ 检查 boxed 字段前后残留的表达式、独立运算符及有数学定界符的过程标记。对这些反例保守弃权。原习题没有用于选择修正规则。',
       '- **实现缺陷，strict 数值比较。** 原函数使用 Decimal.normalize() 后比字符串。−0 与 0 产生不同字符串。默认 28 位精度下，预测 §12345678901234567890123456781§ 和金标 §12345678901234567890123456782§ 会舍入到同一字符串。§historical_exact§ 保留严格末行语法，规范有符号零，并按实际有效位数扩大十进制上下文。历史对账列仍使用原函数。',
       '- **规则局限。** §#### 10.§ 对金标 §#### 10§，原始评分得到字符串 §10.§ 并判错；§#### 24.0§ 对 §#### 24§ 同理。未出现标记的 boxed 文本也不会通过原始评分。明确数值规则对答案后另有解释可以弃权。多个标记时，GSM8K 原始规则取首个匹配，strict 看末行。这些差异均按冻结定义保留。',
       '- **适配与交接。** 核验了 SVAMP 金标 18.0、0.50、负数和零，保持预测串原样。提取函数的输入只有文本，替换金标的回归测试只改变比较结果。对 2,000 条 SVAMP 回答，直接从交接 ZIP 取出的评分入口与实验机结果一致；在修正副本上再次核对两个入口。','',
       '| SVAMP 历史实例 / ID | 原始金标 → 规范金标 | gsm_original 提取 / 判定 | explicit 提取 / 判定 |','|---|---|---|---|']
    for r in get(D/'svamp_examples.json'):
        cells=[]
        for m in ['gsm_original','explicit']:
            e=r['scores'][m];cells.append(f"{e['value'] if e['parsed'] else '未解析'} / {'对' if e['correct'] else '错'}")
        t.append(f"| {r['instance']} / {r['id']} | {r['gold_original']} → §{r['gold_adapted']}§ | "+' | '.join(cells)+' |')
    t+=['','chal-303 的 boxed 25 由 explicit 识别；chal-192 的原始提取串为 §10.§；chal-389 在 §#### 8§ 后继续解释，explicit 弃权。这三题仅用于核验已存记录。[真实案例、原文末尾与两端结果](svamp_examples.json) · [合成反例逐项打印](failure_replays.jsonl)','',
       '## 实际影响与复算','',
       '| 数据集 | 评分 | E6−E0 原差值，pp | 修正后，pp | 修正后配对 95% 区间，pp |','|---|---|---:|---:|---|']
    for p in pairs:
        if p['comparison']=='E6-E0' and p['seed']=='mean' and p['metric'] in ('gsm_original','explicit'):
            t.append(f"| {p['dataset']} | {p['metric']} | {float(p['old_delta_pp']):+.2f} | {float(p['new_delta_pp']):+.2f} | [{float(p['new_lower_pp']):.2f}, {float(p['new_upper_pp']):.2f}] |")
    t+=['','GSM8K 验证 17×200、SVAMP 10×200。GSM8K 另核验历史与复跑的 3,400 对 token 和文本一致，每份只计一次。按固定题号、种子 731908、4,000 次自助抽样复算，三个种子等权，共享 E0。方向六原 48 个配对行的差值与区间均复现。对实际数据，修正前后提取值及判定差异清单为空。历史官方测试维持原口径，未打开官方逐题预测或使用 500 题封存集评分。新增模型前向、生成、训练、下载与 NPU 用时均为零。','',
       '- [预写合成用例](expected.json) · [修前](test_before.json) · [修后](test_after.json) · [金标适配回归](gold_tests.json) · [实际评分代码补丁](scorers.patch)',
       '- [重评计数](evaluation_counts.csv) · [配对差与区间](evaluation_pairs.csv) · [真实逐条修正差异](fix_differences.jsonl) · [覆盖计数](impact_receipt.json)',
       '- [Phase 2 勘误](phase2_erratum.md) · [修订稿](phase2_report_corrected.md) · [报告与模板补丁](phase2_report.patch)。原报告、冻结协议、历史评分器与已交接 ZIP 均保留原版。','',
       '从原项目根目录离线复算。','','§§§bash',f'bash {D.relative_to(P)}/reproduce.sh','§§§','']
    (D/'audit_report.md').write_text('\n'.join(t).replace('§',chr(96)))
if __name__=='__main__':main()

