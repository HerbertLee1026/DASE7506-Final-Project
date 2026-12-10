"""Render the writing-team report from the delivered, recomputed CSV files."""
import csv,json,statistics
from pathlib import Path
B=Path(__file__).resolve().parent
T=B/'tables'
def rows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def read(path):return json.loads(path.read_text())
def md(headers,rows_):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows_])
def fmt(x):return f'{float(x):+.2f}'
def render():
    main=rows(T/'main_table.csv');scores=rows(T/'absolute_scores.csv')
    datasets=['GSM8K_dev','SVAMP_seen','SVAMP_new']
    labels=['GSM8K 开发验证','已见 SVAMP','新 SVAMP（预锁定）']
    cols=['gsm_original','explicit']
    def pair(ds,right,c,s='mean'):return next(x for x in main if (x['dataset'],x['left'],x['right'],x['scorer'],x['seed'])==(ds,'E6-384',right,c,s))
    def effects(right):
        return '，'.join(n+(' 为 ' if n.endswith('SVAMP') else '为 ')+ ' / '.join(fmt(pair(ds,right,c)['delta_pp']) for c in cols)+' 个百分点' for ds,n in zip(datasets,labels))
    def section(ds):
        out=[]
        for ref,n in [('E0-0','原学生 E0'),('E6-96','E6-96'),('E5-384','E5-384 固定轨迹'),('E2-0','E2-SFT')]:
            for c in cols:
                s=[pair(ds,ref,c,i) for i in ('42','123','2026')]; a=pair(ds,ref,c)
                # Each score is always a count against the same 200 question IDs.
                out.append([n,c,'、'.join(r['left_correct'] for r in s),'、'.join(r['right_correct'] for r in s) if ref!='E0-0' else s[0]['right_correct']+'（共用）','、'.join(f"{int(r['net_correct_per_seed']):+}" for r in s),fmt(a['delta_pp']),f"[{fmt(a['ci_low_pp'])}, {fmt(a['ci_high_pp'])}]",f"{float(a['seed_sd_pp']):.2f}"])
        return md(['E6-384 的参照','评分','E6 正确数 /200¹','参照正确数 /200¹','各种子净增题数¹','均差 pp','题号配对 95% 区间 pp','种子 SD pp'],out)
    t=['# Phase 5｜GSM8K 蒸馏训练、开发验证与 SVAMP 泛化',
       '## 三句结论',
       '1. E6-384 相对原学生 E0，在本项目冻结的 gsm_original / explicit 两列下，'+effects('E0-0')+'，因此两列都支持两批 SVAMP 上的计分收益，GSM8K 开发验证的方向随评分改变。',
       '2. E6-384 相对同种子 E6-96，在 gsm_original / explicit 下，'+effects('E6-96')+'，三个题集上各训练种子的两列均多答对了题。',
       '3. E6-384 相对同长度固定轨迹 E5-384，在 gsm_original / explicit 下，'+effects('E5-384')+'，六个题号配对区间都包含零，现有结果不足以确认在线刷新有额外收益。',
       '## 哪些结果可以独立确认',
       md(['证据','实际覆盖','解释范围'],[
       ['GSM8K 开发验证','200 题，23 个实例，4,600 份回答','模型开发及既有对照，有反复观察历史。'],
       ['已见 SVAMP','200 题，16 个实例，3,200 份回答','2,000 条历史回答和 1,200 条新适配器回答，描述性复核。'],
       ['新 SVAMP','200 题，13 个实例，2,600 份回答','本项目记录内预锁定、只执行一次的域外确认，计入此行一次。'],
       ['GSM8K 封存确认','计划 500 题，实际评估 0 题','原锁要求另行决定；本轮保持封存，正确数、准确率和区间均为 NA。']]),
       '原项目列有 1,000 道 SVAMP，去重及 GSM8K 训练题完整题面精确重叠检查后仍有 1,000 道。排除已见 200 道，未在项目中发现额外已用 ID；从 800 道中用种子 42 无放回抽取新 200 道。其权重、评分、样本及顺序先于首次设备评估冻结。项目外或未留痕的开发使用、近义改写及预训练暴露均未知。此次从同一归档重算检验可复算性；独立样本证据来自此前的新 SVAMP 一次性评估。',
       '## 主表',
       '¹ 种子顺序为 42、123、2026，各评分的全体分母均为同一题集的 200 题。下列只有 E0 共用同一组回答。两列评分共享文本，GSM8K 使用原始金标。SVAMP 的 gsm_original 是本项目迁移的 GSM8K 首标记字符串评分，金标 Answer 以精确十进制规范化。explicit 识别明确答案并按精确数值比较。未解析回答进入全体分母，其语义正确性可以未知。']
    for ds,title in zip(datasets,labels):
        t+=['### '+title,section(ds)]
    t+=['### GSM8K 封存确认',
        'E0、三个种子的 E6-384、E6-96、E5-384 均未执行。机器表为每个计划实例保留 expected_questions=500、observed_questions=0 和 NA；没有从开发或官方历史成绩填补。',
        '## 统计口径',
        '比较方向均为左侧减参照。先在相同题号内求二元判分差，再按种子等权平均；每题先保留三种子的相关性，对 200 个题号以 NumPy default_rng(731908) 有放回抽样 4,000 次，取 2.5% 和 97.5% 分位数。种子样本 SD 使用 n−1。区间针对固定这些权重时的题目抽样波动；未作多重比较调整，不能代替更多训练种子的稳定性证据。各题集单独配对。完整 CSV 列出每种子的正确数、全体分母、独对、输、平、净题数和区间；均值行的正确数是每种子的均值，独对、输、平是 600 个种子×题号的累计数。',
        '[各实例正确数与解析数](tables/absolute_scores.csv) · [逐种子与种子均值主表](tables/main_table.csv)',
        '## Phase 2 训练条件与成本',
        '学生为 Qwen2.5-0.5B-Instruct，教师为 Qwen2.5-1.5B-Instruct，教师参数冻结。E2 使用标准解答交叉熵，E3 对固定教师示范做序列蒸馏，E4 在同一教师轨迹上匹配分布，E5 使用训练前冻结的初始学生轨迹，E6 在每次更新前用当前学生生成新轨迹。E4/E5/E6 都在相同生成上下文上以 FP32 计算全词表 student-to-teacher reverse KL，按有效回答 token 平均。正式训练每种子 1,000 题、125 次更新，有效批 8，BF16 eager、LoRA rank 8、alpha 16、q_proj/v_proj，AdamW 学习率 1e−4。',
        '384 扩展保留题序、初始化、样本访问和优化器设置，改变训练生成上限。所有正式评估均为 0-shot、贪心、最多 512 个新增 token。六个 384 组都在第 125 步保存适配器，干净重载后有 1,200/1,200 条验证回答逐 token 一致，第 97 个及之后的有效 token 被纳入训练。']
    tr=rows(B/'evidence/training_runs.csv')
    trtab=[]
    for k in ['E2-0','E3-96','E4-96','E5-96','E6-96','E5-384','E6-384']:
        rr=sorted([r for r in tr if r['instance'].rsplit('-',1)[0]==k],key=lambda r:int(r['seed']))
        assert len(rr)==3
        trtab.append([k,'、'.join(f"{int(r['training_tokens']):,}" for r in rr),'、'.join(f"{float(r['standalone_training_seconds'])/3600:.4f}" for r in rr),'、'.join(f"{float(r['train_peak_gib']):.2f}" for r in rr)])
    t+=[md(['组别','有效训练 tokens（42 / 123 / 2026）','单独训练 NPU·h（同序）','训练峰值 GiB（同序）'],trtab),
        '单独训练时间按各方法独自复现时的预处理归属计算，E4 含其共享教师轨迹成本。三种子 E5 与 E6 的样本、更新次数相同，实际有效 token 和计算量不同。扩展 Phase 2 含训练探针、加载、六个训练作业和验证重载共 3.2409 NPU·小时；扩展 Phase 4 的 19 次模型×题集评估含加载共 0.2390 NPU·小时。两者的总阶段耗时和上表的各组训练耗时使用不同计量边界。',
        '[逐运行训练及资源表](evidence/training_runs.csv) · [权重与适配器 SHA-256](evidence/weight_index.csv)',
        '## 评分敏感性与限制',
        'E6-96 的 3,000 条训练轨迹中，2,830 条达到 96 tokens，9 条正好在第 96 位生成 EOS；23 条满足历史严格末行格式，其中 15 条匹配金标。冻结 explicit 在 E6-96 与 E6-384 训练轨迹中的可解析数为 46/3,000、982/3,000，匹配金标数为 27/3,000、426/3,000。训练统计与未参与优化的验证题分别计量。',
        'GSM8K 开发验证中，E6-384 相对 E6-96 的 80 个主评分独对题次，换为 explicit 后有 65 个仍为 E6-384 独对、11 个双方都对、3 个双方都错、1 个仅 E6-96 对。那 65 个中有 5 个能核实为两侧均有明确数值且由错变对；另外 60 个旧回答两列都未解析。冻结规则下可观测的收益并不足以量化数学推理本身的改善。旧 60 条盲审没有双人裁决结果，本报告未将机器判分记作人工证据。E6 在三个题集两列均低于 E2-SFT，监督基线详见主表。',
        '## 历史官方测试引用',
        '原 Phase 2 在 1,319 道 GSM8K 官方测试题上按历史 strict 得到 E0 0.00%、E1 13.72%、E2 33.74%、E3 5.33%、E4 5.28%、E5 4.12%、E6 3.03%，训练组为三种子等权均值。E6-96 三个种子的原始正确数是 18、60、42，各以 1,319 为分母。该段仅引用原报告和已发布的汇总账本；没有打开官方测试预测，没有重评或用历史测试选方案。384 模型没有官方测试结果。',
        '[原表引文](evidence/official_test_reference.md) · [历史逐种子汇总引文](evidence/official_test_archived_only.csv)',
        '## 复算与交付',
        '可移植复算从包内回答原文调用冻结版本的预测提取函数，分别用 GSM8K 原金标和 SVAMP 十进制金标比较，再按锁定题号重建差值与区间。4,600 份开发验证回答加 5,800 份 SVAMP 回答共 10,400 份，20,800 次评分的提取值和布尔判定全部对上；120 行已完成的种子及均值配对与归档区间一致。Phase 5 新增训练、推理和下载为零。封存集和历史官方预测不在复算输入之内。',
        '[交付说明和执行顺序](README.md) · [复算凭据](tables/replay_receipt.json) · [失败、恢复与未执行事项](evidence/failure_register.csv) · [解封决定依据](evidence/holdout_status.json)']
    (B/'phase5_report.md').write_text('\n\n'.join(t)+'\n')
if __name__=='__main__':render()

