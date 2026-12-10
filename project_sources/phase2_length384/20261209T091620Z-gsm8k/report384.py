"""Render the three registered comparisons without accessing held-out test material."""
from shared import *
import statistics
def write():
 ms=csvs(D/'method_comparison.csv'); runs=csvs(D/'all_experiments.csv');pr=csvs(D/'paired_comparisons.csv')
 cfg=read(D/'config.json');gate=read(D/'probe/budget.json'); probe=csvs(D/'probe/summary.csv')
 source=read(D/'historical_models.json');jobs=list(rows(D/'jobs.jsonl'));good=[r for r in jobs if r['status']=='passed'];bad=[r for r in jobs if r['status']!='passed']
 assert len(good)==6 and len({(r['seed'],r['method']) for r in good})==6
 def meanpair(g,col):return next(r for r in pr if r['comparison']=='E6-384 minus '+g and r['metric']==col and r['seed']=='mean')
 def diffline(g):
  nums=[]
  for c in COL[:2]:
   r=meanpair(g,c);nums.append(f"{c} {float(r['delta_pp']):+.2f} 个百分点（E6 {float(r['E6_correct']):.2f}/200，参照 {float(r['reference_correct']):.2f}/200）")
  directions=[]
  for c in COL[:2]:
   vals=[int(r['net_correct']) for r in pr if r['comparison']=='E6-384 minus '+g and r['metric']==c and r['seed']!='mean']
   directions.append(f"{c} 三个种子的净题数为 "+'、'.join(f'{v:+d}' for v in vals))
  p=[float(meanpair(g,c)['delta_pp']) for c in COL[:2]]
  verdict=('两列均显示平均增加。' if min(p)>0 else '两列均显示平均减少。' if max(p)<0 else '平均变化的方向随评分而变。' if min(p)<0<max(p) else '至少一列平均持平。')
  if g=='E5-384' and all(float(meanpair(g,c)['ci_low_pp']) <= 0 <= float(meanpair(g,c)['ci_high_pp']) for c in COL[:2]):
   verdict += '三个种子的方向不一致，两列的题号配对区间都包含零，本次验证未显示在线轨迹有稳定的额外收益。'
  return '；'.join(nums)+'。'+'；'.join(directions)+'。'+verdict
 text=['# Phase 2｜384-token 训练轨迹的受控比较','',
  '**1．E6-384 对原学生。** 三个种子等权平均，'+diffline('E0'),'',
  '**2．E6-384 对同种子 E6-96。** '+diffline('E6-96'),'',
  '**3．E6-384 对同种子 E5-384。** '+diffline('E5-384'),'',
  '平均题数允许小数。下表给出实测整数与配对净变化，E0 在三个种子中共享。正差表示 E6-384 在这 200 道未参与优化的验证题上多获判正确。','',
  '| 参照 | 训练种子 | 评分 | E6-384 正确 / 总题 | 参照正确 / 总题 | 净多答对 | 准确率差，pp | 赢 / 输 / 平 | 题号配对 95% 区间，pp |','|---|---:|---|---:|---:|---:|---:|---|---|']
 for r in pr:
  if r['seed']=='mean' or r['metric'] not in COL[:2]:continue
  text.append(f"| {r['comparison'].split(' minus ')[1]} | {r['seed']} | {r['metric']} | {r['E6_correct']}/200 | {r['reference_correct']}/200 | {int(r['net_correct']):+d} | {float(r['delta_pp']):+.2f} | {r['wins']} / {r['losses']} / {r['ties']} | [{float(r['ci_low_pp']):.2f}, {float(r['ci_high_pp']):.2f}] |")
 text+=['','## 配置、对照和验收','',
 '训练集、题序、200 题验证集、初始 LoRA 张量摘要和历史 E5/E6 逐种子对齐。唯一主动更改的训练超参数是将最多新增 token 从 96 改为 384。E6 每次更新前从当前学生采样，E5 在第一次参数更新前从初始学生采完并冻结全部 1,000 条。每个正式组一轮 125 次 AdamW 更新，微批 8，累积 1。温度 1，top-k 0、top-p 1；BF16 eager 前向、冻结教师、FP32 全词表学生到教师 reverse KL，对全部有效新增 token 等权平均。首 EOS 计入。LoRA rank 8、alpha 16、q_proj/v_proj、无 dropout，学习率 1e−4，梯度裁剪 1。模型只读本地加载。每个种子从同一初始学生开始。','',
 '逐次记录实际采样和优化器前后的 LoRA 摘要。首批分别核对 prompt、右侧训练 padding、首 EOS、有效 mask 以及用于预测第 97 个回答 token 的 logit 索引；用独立分块求和核对整个 KL 的 token 均值，记录第 97 个位置的梯度。各组的 checkpoint-125 在干净基座重载后，对整套验证题的 200 条新增 token 序列与保存前完全一致。日志中 evaluation_live 仅为重载核验，验证分母固定为 200。','',
 '验证使用 3A 的原指令、0-shot、左填充、贪心、最多 512 个新增 token、96＋96＋8 的题目批布局。主列为冻结版 gsm_original，explicit 为冻结版格式敏感性列，historical 为旧 strict 对账列。验证题未参与训练，本阶段没有独立测试结果；历史正式测试和封存集未打开。','',
 '## 训练前核查和前缀探针','',
 '旧 E6-96 的 3,000 条训练轨迹中，2,830 条达到 96，9 条的第 96 个 token 是 EOS，23 条满足 strict，15 条的严格提取值与金标相等。触顶与语义是否完成分别记录。冻结验证上，原学生与教师的 gsm_original 为 0/200、32/200，explicit 为 54/200、34/200。验证题 4097 两者均算得 110，仅教师按标记收尾；第 5677 题教师把 4,500÷90 写成 49.44，学生给出 50。两列对师生排位不同，无法凭模型规模断定普遍的数学能力优势。[原文核对](baseline_review.md)','',
 '探针从历史 1,000 道训练题使用 Random(42).sample 无放回抽 200 题。每个角色每题只采样一份回答，以下比较同一 token 序列的前 96 位和全部至 384 位。EOS 后不延长。','',
 '| 角色 | 评分 | 可提取 96→384 | 新增 / 失去可提取 | 正确 96→384 | 净增正确 | 96 内遇 EOS | 384 前遇 EOS | 达到 384 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in probe:
  text.append(f"| {r['role']} | {r['column']} | {r['parsed96']}→{r['parsed384']} | {r['newly_parsed']} / {r['lost_parse']} | {r['correct96']}→{r['correct384']} | {int(r['correct384'])-int(r['correct96']):+d} | {r['eos_by_96']} | {r['early_eos_before_384']} | {r['hit384']} |")
 text+=['','训练题 4353 的学生在第 96 位仍在说明三个月累计储蓄 85，之后才减去 75，并给出 boxed 10。训练题 2045 的教师在 60 token 内给出 #### 38 并遇 EOS。配对探针说明额外篇幅如何改变这些回答，正式训练的效果由上面的验证比较衡量。见 [探针统计](probe/summary.csv)。','',
 '## 各组计算成本、触顶和解析','',
 '| 组 / 长度 | Seed | 训练有效 token | 训练 NPU-h | 完整作业 NPU-h | 训练峰值 GiB | 训练触顶 % | 训练解析 %（原始 / 明确） | 验证触顶 % | 验证解析 %（原始 / 明确） |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 def fmt(x,n=2):return '—' if x in ('NA','') else f'{float(x):.{n}f}'
 seedrows=[r for r in ms if r['row_type']=='seed']
 for r in seedrows:
  if r['metric']!='gsm_original':continue
  e=next(x for x in seedrows if x['instance']==r['instance'] and x['metric']=='explicit')
  text.append(f"| {r['method']} / {r['training_generation_limit']} | {r['seed']} | {int(r['train_tokens']):,} | {fmt(r['physical_train_h'],4)} | {fmt(r['run_device_h'],4)} | {fmt(r['train_peak_gib'])} | {fmt(r['train_cap_pct'])} | {fmt(r['train_parse_pct'])} / {fmt(e['train_parse_pct'])} | {fmt(r['val_hit_cap_pct'])} | {fmt(r['extraction_pct'])} / {fmt(e['extraction_pct'])} |")
 text+=['','训练 NPU-h 含该作业在线/离线生成、更新、保存和常规记录，排除加载及验证。历史完整作业取原 Phase 2 meta.elapsed，原验证准确率则复用 Phase 3A new_validation。新作业按子进程从启动到退出计时，含两次验证及额外核验。E0/E1 的训练 token 与训练耗时为零。E2 使用标准解答，无生成轨迹上限。E4 与 E3 共享历史教师轨迹，E4 表列自身实际物理开销；E3/E4 只提供历史 96 背景。训练峰值为分配器实测 allocated。样本访问与更新数已匹配，实际 token、生成成本和新增审计开销有别。','',
 '## 三种子波动与适用范围','',
 '| 比较 | 评分 | 均值差，pp | 种子样本 SD，pp | 题目配对 95% 区间，pp |','|---|---|---:|---:|---|']
 for r in pr:
  if r['seed']=='mean' and r['metric'] in COL[:2]:
   text.append(f"| {r['comparison']} | {r['metric']} | {float(r['delta_pp']):+.2f} | {float(r['seed_sd_pp']):.2f} | [{float(r['ci_low_pp']):.2f}, {float(r['ci_high_pp']):.2f}] |")
 text+=['','区间采用种子 731908 对同一批题号作 4,000 次配对重采样。跨种子比较每次抽取同一组题号；三种子训练波动用样本 SD 另报。三组对照回答原学生、历史在线 96、同长度固定学生三个不同的问题。历史 96 与新 384 跨运行比较，设备占用与墙钟条件可能不同。结论范围为本次模型组合、题目及评分口径。','',
 '## 预算、失败记录和复算','']
 receipt=read(D/'probe/device_receipt.json');consumed=receipt['elapsed_s']+sum(r['elapsed_s'] for r in jobs)
 text += [f"逻辑 NPU 0 一张，本次映射板 6、物理芯片 12，Ascend910_9382。原计划上限 10 NPU-h，每作业 3,600 秒，新增磁盘上限 150 GiB，自由空间下限 35 GiB。学生和教师探针首批各 {gate['first_batches_s']['student']:.2f}、{gate['first_batches_s']['teacher']:.2f} 秒，首批外推正式矩阵含验证约 {gate['estimated_six_training_eval_seconds']/3600:.2f} 小时。探针实测 {receipt['elapsed_s']/3600:.4f} 小时，含失败尝试的本轮单卡总占用 {consumed/3600:.4f} 小时。正式组完成 {len(good)}/6，失败尝试 {len(bad)} 次。准入只读取技术凭据、耗时及存储。",'',
 '完整超参在 [config.json](config.json)，训练与验证 ID 在 [split.json](split.json)，每个运行的 effective.json 含实际命令、源文件哈希、输入与预期初始权重摘要。实际适配器及逐题预测位置见 [weights.csv](weights.csv)。[实验清单](all_experiments.csv) · [分组结果](method_comparison.csv) · [配对题号](paired_comparisons.csv) · [阶段计时](stage_timing_summary.csv) · [失败记录](failures.csv)。','',
 '在本目录离线复算，无需重新训练。','','~~~bash','bash run summarize.py','python3 -B report384.py','~~~','']
 (D/'phase2_report.md').write_text('\n'.join(text))
 with (D/'failures.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['id','method','seed','returncode','elapsed_s','log']);w.writeheader()
  for r in bad:w.writerow({**{k:r[k] for k in ['id','method','seed','returncode','elapsed_s']},'log':r['path']+'/console.log'})
if __name__=='__main__':
 from verify_matrix import main as verify
 verify()
 write()
 receipt=read(D/'matrix_verification.json')
 with (D/'phase2_report.md').open('a') as stream:
  stream.write(f"\n六个正式组共保存 {receipt['unique_training_trajectories']:,} 条训练轨迹、{receipt['unique_formal_validation_predictions']:,} 条唯一验证预测。重载核验逐条重现全部验证输出。验收时本目录已分配 {receipt['disk_allocated_bytes_at_verify']/2**20:.2f} MiB。")
  stream.write(" [逐组技术验收](technical_acceptance.csv) · [完整性与资源核对](matrix_verification.json) · [环境](environment.json) · [配置差异](config_diff.json) · [实际探针案例](probe/examples.json)\n")


