from collections import Counter,defaultdict
from statistics import mean,stdev
from io3 import *
def mdtable(header,data):
 return ['| '+' | '.join(header)+' |','|'+ '|'.join(['---']*len(header))+'|']+['| '+' | '.join(map(str,r))+' |' for r in data]
def main():
 ac=read(D/'receipts/analysis_counts.json');audit=read(D/'receipts/final_verify.json');device=rows(D/'receipts/budget.jsonl');ends=[x for x in device if x['event']=='end']
 fail=[
 dict(step='probe entry',instance='all',status='recovered-before-device-load',impact='syntax error in diagnostic log field, zero generated',log='logs/probe-01.log',device_budget_s=ends[0]['elapsed_s'],recovery='renamed duplicate keyword and checked compilation; successful retry in logs/probe-02.log'),
 dict(step='human review',instance='60 sampled outputs',status='pending',impact='human agreement, false accepts and misses unknown',log='review/',device_budget_s=0,recovery='two human raters independently return worksheets, then adjudicate'),
 dict(step='CPU FP32 reference',instance='E0/E1 and adapters',status='skipped',impact='cross-backend numerical drift unverified',log='probe_plan.json',device_budget_s=0,recovery='explicit existing authorization for CPU checkpoint inference plus available RAM'),
 dict(step='published recipe',instance='Qwen instruct public table',status='partially identifiable',impact='cannot attribute published gap to single factor',log='protocol_sources.md',device_budget_s=0,recovery='original evaluation version, input, decoding and scoring receipt'),
 dict(step='sealed data',instance='official historical test and 500 holdout',status='reserved by design',impact='no new test-side inference or assessment',log='splits.json',device_budget_s=0,recovery='separate future decision for holdout after protocol confirmation')]
 if ac['missing']:
  for k,v in ac['missing'].items():fail.append(dict(step='formal validation',instance=k,status='incomplete',impact=str(v),log='logs/formal-01.log',device_budget_s=None,recovery='check ledger and repair cause before missing-only resume'))
 table(D/'failures.csv',fail)
 hist=csvs(D/'same_text_totals.csv');ci={x['column']:x for x in csvs(D/'question_cluster_bootstrap.csv')};stats=csvs(D/'summary.csv');agg=csvs(D/'seed_summary.csv')
 labels=dict(historical='历史 strict',gsm_original='GSM8K 原始',harness_strict='harness strict',harness_flexible='harness flexible',explicit='项目明确最终数值')
 pairs=csvs(D/'paired_summary.csv')
 def pc(r,k):return f"{float(r[k]):.2f}"
 def pgrid(x):
  t=ci[x['method']]
  return [labels[x['method']],f"{x['correct']}/{x['n']}",f"{x['parsed']}/{x['n']}",x['wins'],x['losses'],t['ties'],t['unique_ids_changed'],f"{pc(t,'delta_pp')} [{pc(t,'lower95_pp')}, {pc(t,'upper95_pp')}]"]
 def lookup(src,m,col):return next((r for r in agg if r['source']==src and r['method']==m and r['column']==col),None)
 def cell(r):
  if not r:return 'NA'
  return pc(r,'correct_pct_mean')+(f" ± {pc(r,'correct_pct_sample_sd')}" if r['correct_pct_sample_sd'] else '')
 mgrid=[];sgrid=[]
 for method in ['E0','E1','E2','E3','E4','E5','E6']:
  mgrid.append([method]+[cell(lookup('new_validation',method,k)) for k in labels])
  for r in stats:
   if r['method']==method and r['source']=='new_validation' and r['column']=='gsm_original':
    sgrid.append([method,r['seed'],r['correct'],r['parsed'],r['n'],pc(r,'correct_of_parsed_pct') if r['correct_of_parsed_pct']!='NA' else 'NA',r['hit_cap_n'],r['length_stop_n']])
 interpret=[]
 for base in ['E2','E5']:
  cmp=[p for p in pairs if p['family']=='paired_methods' and p['source']=='new_validation' and p['column']=='gsm_original' and p['first']==base]
  if cmp:
   changes=[float(p['delta_pp']) for p in cmp]
   interpret.append(f"E6 相对 {base} 的平均差为 {mean(changes):+.2f} 个百分点；{len(changes)} 个种子中，{sum(x>0 for x in changes)} 个正向、{sum(x<0 for x in changes)} 个负向。")
 paired=[]
 for p in pairs:
  if p['family']=='paired_methods' and p['source']=='new_validation' and p['column']=='gsm_original':
   paired.append([p['second']+' − '+p['first'],p['instance'],p['wins'],p['losses'],p['ties'],f"{pc(p,'delta_pp')} [{pc(p,'ci95_lower_pp')}, {pc(p,'ci95_upper_pp')}]"])
 fixed=[x for x in pairs if x['family']=='same_scorer_regeneration'];different={k:sum(int(x['wins'])+int(x['losses']) for x in fixed if x['column']==k) for k in labels}
 num=[r for r in rows(D/'numerics.jsonl') if 'disabled_vs_clean' in r]
 ledger=sum(x['elapsed_s'] for x in ends);computed=sum(float(c['generate_s']) for c in csvs(D/'evaluation_cost.csv'))
 dest=D/'phase3a_report.md';blind=audit['blind_count'];fd=read(D/'receipts/flex_diagnosis.json')
 sections=['# Phase 3A｜GSM8K 评估协议审计与基线复核','',
 '**同一回答上更换评分器。** 17 个实例回答相同的 200 道验证题，共 3,400 条。相对旧 strict，GSM8K 原始评分使 25 条翻转，涉及 17 个不同题号。24 条由错转对，1 条由对转错，正确数由 423 增至 446。按题号聚类的净增为 0.68 个百分点，95% 区间 [0.35, 1.12]。','',
 f"**固定评分器重新生成。** {ac['paired']:,} 条新旧回答已按实例和题号配对，新增 token 序列变化 {ac['changed_tokens']} 条，解码文本变化 {ac['changed_text']} 条，GSM8K 原始判定翻转 {different['gsm_original']} 条。开发题 6911 改变批布局可重现学生和教师的低分差分叉；正式复核保留原布局。详见 [逐题对比](generation_changes.jsonl) 及 [开发探针](receipts/batch_probe.jsonl)。",'',
 '## 证据与边界','',
 '使用本地已固定的 Qwen2.5-0.5B、1.5B Instruct 和 E2–E6 的最终步 125 适配器。历史预测、源码及权重重新定位并取 SHA-256。历史指标区分三个层次：从原报告读取的陈述；从 CSV 与 result.json 复算的计数；从保存 token 重新解码、对照原始金标得到的验证逐题复现。三者在可比口径上一致。官方测试 22,423 行只查行数、字节哈希与既有汇总。报告中的官方第 0 题原判保留，未用于设计规则。','',
 'E6 三个种子在旧官方测试的正确数 18、60、42，解析数 41、127、92，分母均为 1,319。历史训练轨迹达到 96-token 上限共 2,830/3,000；旧官方测试生成达到 512-token 上限共 113/3,957。两项来自不同记录。达到预算上限不能证明语义没有完成。','',
 '固定验证集沿用 200 个 GSM8K train 行号及顺序。开发集 32 题，独立保留集 500 题，按种子 731907 抽取。对 5 组划分的 10 种配对核查规范化题面，精确重叠均为 0。选取开发/保留题时也排除了与既用题、官方题和此前入选题的 5 词 shingle Jaccard ≥0.8 的近重复；此规则无法排除同义改写、共同题型以及预训练暴露。官方只使用自动题面指纹。保留集未推理或评分。','',
 '## 同一历史验证输出上的五列结果','',
 *mdtable(['评分器','正确/全体','解析/全体','旧错新对','旧对新错','平','涉及题号/200','净增 pp [题目 bootstrap 95%]'],[pgrid(x) for x in hist]),'',
 '3,400 是回答数，统计不确定性通过共同重采样 200 个题号、同时保留所有实例得到。上表“平”包括两种评分都正确或都错误。每个实例的所有评分器两两配对和翻转 ID 在 paired_summary.csv、paired_ids.jsonl。解析成功仅表示提取器返回了一个候选。','',
 '两个验证例解释了翻转方向。E1 的 train 行号 4820 末行为 #### 70%，旧 strict 拒绝尾随百分号，原始实现抽到 70，与金标相同。E6、Seed 123 的行号 6246 末行为 #### 24.0，金标字符串 24。旧评分按数值判对，原始实现按字符串判错。完整回答、片段及字符位置在 rescores.jsonl。','',
 f"harness flexible 单列有 {fd['only_flexible_correct']} 条仅它判对，另四列都判错。{fd['wrong_tail_operand_after_numeric_operand_and_operator']} 条可定位到形如“数值 运算符 尾数字”的末操作数，项目明确答案列弃权且 flexible 判错。它们是机器筛出的误捡风险样本。语义上的误收、漏收及总体误判率均需人工证据。两个未训练基线在 flexible 下正确数为 114/200、79/200，在原始规则下为 0/200、32/200。评分选择足以改变两者排序。验证题 6973 的教师回答明确写到需要 300 小时，随后复述水箱容量的 3/4。金标是 300，flexible 实际提取的是分母 4。这是一条可直接从文本和字符位置复核的漏收案例，未计入人工盲审。",'',
 '## 固定协议的验证表现','',
 '以下单位为准确率 %。基线各一次；训练组为三个种子等权平均 ± 样本标准差。主指标在查看验证重评分前已固定为 GSM8K 原始。两个 harness 列仅在同一文本上应用其过滤器。','',
 *mdtable(['组']+list(labels.values()),mgrid),'',
 *mdtable(['组','种子','原始评分正确','原始解析','总数','正确/已解析 %','触及512','因长度停止'],sgrid),'',
 '完整评分列的逐种子分子、分母、条件正确率、格式合规率、触顶率、EOS 终止数见 summary.csv。分母为 0 的条件正确率标为 NA。模型间题目配对如下，赢输均从 E6 的方向计。','',
 *mdtable(['比较','种子','赢','输','平','差 pp [95% 区间]'],paired),'',
 ' '.join(interpret),'',
 '每个区间使用固定种子 731908 及 4,000 次成对题号重采样。跨训练种子波动由上表样本标准差表示。上述证据限定在此验证划分。','',
 '## 输入、数值、加载与人工证据','',
 f"选定逻辑 0 的 Ascend910_9382，BF16 eager，未合并适配器，按同一 96+96+8 布局贪心生成。最大实际输入张量宽度 {audit['max_padded_input_width']}，模型上下文 32,768。两种基座无 LoRA，15 份适配器逐键、形状、载入内容、激活状态均核实。两个开发前缀共 {len(num)} 个适配器-位置对，禁用恢复裸模型，启用均改变 logits；同卡重复与重载的最大差均为 0。跨后端未验证。",'',
 '开发集只对两个固定题号做了 12 条生成。混长与单题比较中，行号 1663 的两个基线各自 token 序列完全一致；6911 的学生在新增 token 偏移 1、教师在 117 处分叉。单题均为最高分并列；混长布局前两名分差分别为 0.125 与 0.250。历史 helper 同布局直接回放得到完全相同的 token。此次没有改变模板、停止条件或权重来提高分数。','',
 f"从开发及历史验证抽出 {blind} 条盲审样本，两套独立空白表和裁决表已交付，已收到人类判定 0 份。人工一致率、误收与漏收均为 NA。私有映射单独保存；不要向盲审者发送。加抽样本不直接估计总体误判率。",'',
 '## 执行成本与下一次决定','',
 f"单个 NPU 累计设备任务墙钟 {ledger:.2f} 秒（{ledger/3600:.4f} NPU·小时，预算 2）。包含解释器启动、模型载入、重载、开发探针、正式评估及失败尝试；纯 CPU 文本复算不计入设备小时。正式生成批次合计 {computed:.2f} 秒；分实例用时在 evaluation_cost.csv。该表相邻写盘间隔均取同一文件系统时钟，目录挂载端和执行节点约有六分钟时差；总预算始终用执行节点单调时钟。首次编译阶段启动失败已计入 ledger。复跑矩阵完成 {ac['new']:,}/3,400，官方测试新增与重评分均为 0。",'',
 '建议先完成这 60 条双人盲审，新增 NPU 预算为 0。触发条件为两份独立表齐备并完成分歧裁决；届时分别核算 flexible 的误收风险与严格规则的格式漏收。若要据此更改正式主指标，应另行登记决策和规则，在未使用的保留集上独立确认。当前证据支持报告评分器敏感性；对于训练轨迹长度、教师规模或调度效果，本次审计没有提供因果检验。','',
 '## 可复算材料','',
 '[协议锁](protocol.lock.yaml) · [来源核对](protocol_sources.md) · [输入与加载](generation_audit.md) · [逐题证据索引](evidence_index.csv) · [总表](summary.csv) · [配对行号](paired_ids.jsonl) · [盲包](blind_review.jsonl) · [未决事项](failures.csv) · [离线命令](README.md)']
 dest.write_text('\n'.join(sections)+'\n')
 evidence=[]
 for p in sorted(D.rglob('*')):
  if not p.is_file() or p.name=='evidence_index.csv' or 'cache' in p.relative_to(D).parts:continue
  evidence.append(dict(path=str(p.relative_to(D)),size_bytes=p.stat().st_size,sha256=sha(p)))
 table(D/'evidence_index.csv',evidence)
if __name__=='__main__':main()
