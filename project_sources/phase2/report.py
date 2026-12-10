from collections import Counter,defaultdict
from pathlib import Path
import statistics as st
import csv
from phase2.common import PH,PLAN,lines,read,required
from phase2.analysis import NAMES


def fmt(v,n=2):
    return "—" if v is None else f"{v:.{n}f}"

def write(data,agg,timing,pairs,inventory):
    val={r["method"]:r for r in agg if r["split"]=="validation"}
    test={r["method"]:r for r in agg if r["split"]=="test"}
    e0,e1,e2,e3,e4,e5,e6=[test[k] for k in NAMES]
    measured=[r for r in inventory if r["phase"]==2 and r["status"]=="passed"]
    failed=[r for r in inventory if r["phase"]==2 and r["status"]=="failed"]
    valtable=["| 方法 | 训练种子数 | 验证准确率 % | 测试准确率 % ± 样本 SD | 对 E0 提升 pp | 教师差距恢复 % | 测试解析 % |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    perf=["| 方法 | 有效训练 token | 生成 token | 单独复现实验训练 NPU-h | 更新和预处理 token/s | 训练峰值 GiB | 每训练 NPU-h 提升 pp |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for k,r in test.items():
        acc=fmt(r["accuracy_pct"])
        if r["n_seeds"]>1: acc+=" ± "+fmt(r["accuracy_pct_sd"])
        valtable.append(f"| {k} {NAMES[k]} | {r['n_seeds'] if k not in ('E0','E1') else '基线一次'} | {fmt(val[k]['accuracy_pct'])} | {acc} | {fmt(r.get('gain_pp'))} | {fmt(r.get('gap_recovery_pct'))} | {fmt(r['extraction_pct'])} |")
        if k not in ("E0","E1"):
            perf.append(f"| {k} | {r['train_tokens']:,.0f} | {r['rollout_tokens']:,.0f} | {r['standalone_train_h']:.4f} | {r['train_tokens_per_s']:.1f} | {r['train_peak_gib']:.2f} | {fmt(r.get('gain_pp_per_train_h'))} |")
    timegroups=defaultdict(lambda:defaultdict(list))
    for r in timing:
        if r["kind"]=="train" and r["period"]=="all":
            timegroups[r["method"]][r["stage"]].append(r["seconds"])
    avg=lambda m,k:st.mean(timegroups[m][k])
    pct=100*avg("E6","online_generation")/(e6["physical_train_h"]*3600)
    shared=e4["standalone_train_h"]-e4["physical_train_h"]
    hours=sum(r.get("hours") or 0 for r in inventory if r["phase"]==2)
    inclusive_hours=sum(r.get("controller_start_to_verified_h") or r.get("hours") or 0 for r in inventory if r["phase"]==2)
    lock=read(PH/"locks/test.json");gate=read(PH/"locks/budget-42.json")
    diagnosis=required("diagnosis","all",42)
    diag=lines(diagnosis/"distributions.jsonl");teacher=read(diagnosis/"teacher.json")
    trace=read(diagnosis/"trace.json")
    ce=read(diagnosis/"ce_equivalence.json")
    device_files=[p for d in (diagnosis/"npu-profile").rglob("device_*") if d.is_dir()
                  for p in (d/"data").glob("*") if p.is_file() and p.suffix!=".done" and p.stat().st_size]
    assert device_files, "Device profiling produced no raw device data"
    mechanisms=[]
    for k in ["E0","E2","E3","E4","E5","E6"]:
        sub=[s for s in diag if s["method"]==k]
        mechanisms.append(f"| {k} | {st.mean(x['kl'] for x in sub):.4f} | {st.mean(x['student_entropy'] for x in sub):.4f} | {100*st.mean(x['top5_overlap'] for x in sub):.1f} |")
    detail=[]
    for p in pairs:
        detail.append(f"| {p['comparison']} | {p['seed']} | {p['difference_pp']:.2f} | {p['wins']} / {p['losses']} | [{p['item_bootstrap95_low']:.2f}, {p['item_bootstrap95_high']:.2f}] |")
    err=lines(PH/"error_analysis.jsonl")
    base_case=next(q for q in err if q["method"]=="E0" and q["row"]==0)
    base_suffix=" ".join(base_case["output_suffix"].split())[-115:]
    examples=[]
    for kind in ("no_parse_at_cap","no_parse_before_cap","parsed_wrong","correct"):
        sub=next((q for q in err if q["seed"]==42 and q["method"]=="E6" and q["category"]==kind),None)
        if sub:
            suffix=" ".join(sub["output_suffix"].split())[-110:].replace("|","／")
            examples.append(f"- 官方题 {sub['row']}（零起始），自动类别 {kind}，标准答案 {sub['gold']}，提取值 {sub['extracted']}，生成 {sub['length']} token。输出末尾为「{suffix}」。")
    support=all(p["item_bootstrap95_low"]>0 for p in pairs if p["comparison"]=="E6-E5")
    msg="各训练种子中，在线组相对固定学生组的逐题差异区间下界均大于零。" if support else "逐题配对结果未在所有训练种子上支持在线组稳定优于固定学生组。"
    change=e6["accuracy_pct"]-e5["accuracy_pct"]
    decision=("先登记一个小型固定间隔与标准在线的配对假设试验，记录旧策略相对当前策略的 KL、陈旧步数与每次生成成本。" if support else
              "优先检查教师输出的答案完成率、96-token 训练轨迹截断和跨种子稳定性。先验证蒸馏能否稳定改善严格评分，再决定是否研究刷新间隔。")
    gen=[]
    for k in ["E3","E4","E5","E6"]:
        counts=[]
        for r in data:
            if r["method"]==k and r["split"]=="validation":
                lengths=[n for s in lines(PH/"runs"/r["model_run"]/"steps.jsonl") for n in s["lengths"]]
                counts.append(100*sum(i==96 for i in lengths)/len(lengths))
        gen.append(f"{k} {st.mean(counts):.1f}%")
    rollout=list(csv.DictReader((PH/"products/rollout_summary.csv").open()))
    parse_rates={m:100*sum(int(r["parsed"]) for r in rollout if r["method"]==m)/sum(int(r["n"]) for r in rollout if r["method"]==m) for m in ("E3","E5","E6")}
    audit=read(PH/"products/final_audit.json")
    target_gib=sum(p.stat().st_size for p in (PH/"runs").glob("*-train-E4-*/target-*.pt"))/2**30
    content=["# Phase 2 正式对照实验","",
        f"在 1,319 道 GSM8K 官方测试题上，SFT、Sequence KD、OPD 的三种子平均准确率分别为 {e2['accuracy_pct']:.2f}%、{e3['accuracy_pct']:.2f}%、{e6['accuracy_pct']:.2f}%。E6 相对 E5 差 {change:+.2f} 个百分点。{msg}",
        "","## 实验协议","",
        "Qwen2.5-0.5B-Instruct 学生与 1.5B-Instruct 教师，单个 Ascend910_9382 逻辑设备 0。每种子每组 1,000 道题，一轮，微批 8、累积 1、更新 125 次。每个种子内题序与初始 LoRA 权重摘要相同。BF16 模型前向，rank 8/alpha 16，q_proj、v_proj，无 dropout，AdamW，学习率 1e-4，FP32 全词表反向 KL，逐有效 token 平均。实际 token 总数和计算时间因方法而异。",
        "","训练生成上限 96，temperature=1，无 top-k/top-p 截断。全部验证与测试采用同一贪心生成、512-token 上限及严格末行答案提取。训练、验证互斥；正式验证保留原 32 道并扩展至 200。Phase 1 对官方测试做过文件和标准答案格式校验，未运行官方测试预测。Phase 2 仅用验证集确认教师。E0/E1 在验证集的正确数为 0 和 30，1.5B 教师通过预登记门槛。",
        "",f"于 {lock['locked_at']} 固定最后一步 checkpoint、协议 SHA-256 和全部测试行号，再统一执行测试。对 17 个模型实例各保存 1,319 条独立预测。此前的拆分检查只比较规范化问题文本，训练、验证及官方测试之间的精确重叠为 0。语义近重复与预训练暴露未检验。未用测试结果选择配置或 checkpoint。",
        "","## 准确率与计算成本","",*valtable,"",*perf,"",
        "表中训练组报告 Seed 42、123、2026 的等权平均。样本标准差使用 n−1 分母。E0/E1 为同一确定性基线，只各测一次。教师优于初始学生时，差距恢复率等于（模型准确率−学生基线）/（教师基线−学生基线）。每训练小时提升以本组独立端到端训练耗时为分母，短训练可产生较大的比值。",
        "",f"E4 实际读取同种子 E3 的教师 token，离线缓存全词表 BF16 教师目标。独立成本给 E4 加回平均 {shared:.4f} NPU-h 的教师轨迹生成；整阶段物理成本只计实际生成一次。E5 的全部学生轨迹在更新前冻结。E6 的每批轨迹版本等于本步前的更新数，零跨步复用。训练耗时包括数据、预生成/读写、打分、优化和保存。另列验证、测试与完整运行小时。能耗数据未作计量。",
        "",f"固定学生与在线学生的独立训练成本均值分别为 {e5['standalone_train_h']:.4f} 和 {e6['standalone_train_h']:.4f} NPU-h。每题只访问一次，两组都生成 1,000 条轨迹。这里可以比较初始策略和当前策略采样的效果；同一题多次访问时降低刷新频率能节省多少计算，仍需独立实验。",
        "",f"三个种子的 E4 正式全词表缓存合计 {target_gib:.2f} GiB，保留在对应运行目录。单独训练成本不含模型加载、最终验证、重载校验及测试，完整运行小时含这些实际观测阶段。",
        "","## 配对结果和误差来源","",
        f"初始学生在官方第 0 题输出末尾为「{base_suffix}」，标准答案为 {base_case['gold']}，严格提取结果为 {base_case['extracted']}。主指标同时受数学作答与最终格式遵循影响。该案例沿用冻结的评分结果。","",
        "| 差值 | Seed | 提升 pp | 赢 / 输题数 | 题目层面配对 bootstrap 95% 区间，pp |","|---|---:|---:|---:|---:|",*detail,"",
        "同一模型对在相同题号上配对，2,000 次题目重采样。区间只刻画固定已训练模型在题目层面的不确定性。跨训练随机性另用三种子的样本标准差表示。",
        "",f"训练生成触及 96 个 token 的比例为 {'，'.join(gen)}。官方测试 E6 平均输出 {e6['mean_generated']:.1f} token，达到 512 上限 {e6['hit_cap_pct']:.2f}%，可解析 {e6['extraction_pct']:.2f}%。末行格式失败计错，不能仅由这一类别判定算术是否正确。以下例子通过固定顺序按类别自动抽取。","",*examples,
        "",f"对训练后保存的轨迹离线解码，严格解析成功率为 E3 {parse_rates['E3']:.2f}%、E5 {parse_rates['E5']:.2f}%、E6 {parse_rates['E6']:.2f}%；E4 与 E3 共享同一文件。这项诊断没有参与筛题、奖励或更新。标准解答为 SFT 提供完整最终答案，固定长度的模型轨迹可能在得出答案前结束；此处观察到的关联仍需要受控的轨迹长度实验检验。",
        "","## 分布与性能诊断","",
        f"在首 8 道验证题上固定 E0 生成前缀，取每题最多 32 个 token，共 {teacher['positions']} 个位置。学生间比较使用相同张量位置。教师 entropy 为 {teacher['entropy']:.4f} nats，top-5 overlap 为两个集合交集大小除以 5。","",
        "| 方法 | KL(student‖teacher) | 学生 entropy | top-5 overlap % |","|---|---:|---:|---:|",*mechanisms,"",
        f"E6 平均在线生成 {avg('E6','online_generation'):.1f} 秒，占其实际训练 wall time {pct:.1f}%。教师打分 {avg('E6','teacher_forward'):.1f} 秒，学生前向 {avg('E6','student_forward'):.1f} 秒，KL 和抽样诊断 {avg('E6','loss'):.1f} 秒，反向 {avg('E6','backward'):.1f} 秒，优化器 {avg('E6','optimizer'):.1f} 秒。各段使用同一设备上的同步边界，绝对用时受同步开销影响。",
        "",f"E4 平均离线教师打分 {avg('E4','offline_teacher'):.1f} 秒，写/读目标张量 {avg('E4','target_write'):.1f}/{avg('E4','target_read'):.1f} 秒。E6 训练张量填充占比平均 {e6['padding_pct']:.1f}%。这些值反映可测负担；未进行设备传输带宽或逐算子反事实实验，不能据此断言某传输或短序列算子是根因。首批与后续批的均值、P95 和内存增量见 stage_timing_summary.csv。正式耗时与单独采集的 NPU trace 分开。",
        "",f"单独的 CANN trace 重放 Seed 42 的 E6 首个更新，复用同一批 8 条轨迹。原始与重放的 reverse KL 分别为 {trace['original_loss']:.9f} 和 {trace['loss']:.9f}。采到 {len(device_files)} 个非空设备数据文件，范围覆盖教师打分至优化器更新。此 trace 启用形状记录、无预热、不含 rollout，未采集 AIC 硬件计数器。正式阶段耗时均取常规同步日志。同设备 7 个有效位置的 CE 等价检查得到损失绝对差 {ce['loss_abs_delta']:.2e}，梯度最大绝对差 {ce['grad_max_abs_delta']:.2e}。",
        "",f"本阶段有 {len(measured)} 条已通过的阶段运行记录、{len(failed)} 条失败记录。按 meta.json 的实际占用墙钟累加，共 {hours:.3f} 单逻辑设备小时（含 pilot、验证、独立测试及诊断；不含 Python 导入、队列等待和离线汇总）。Seed 42 完成后的全套外推为 {gate['projected_hours']:.2f} 小时。基线首次验证 200 道题，所有正式 checkpoint 已重载验证。",
        "",f"最终从 token ID 重新解码并核对标准答案，复核 {audit['counts']['validation_scored_rows']:,} 条验证预测、{audit['counts']['test_scored_rows']:,} 条测试预测和 15 份最终适配器。22 个共享输入的内容哈希及修改时间与 Phase 1 一致。有 {audit['other_process_jobs']} 个运行在芯片 0 的周期性快照中同时观测到其他进程；时间对照应结合各次监控记录解释。",
        "",f"对有控制器开始/验收时间戳的运行，改用包含解释器启动及自动验收的完整间隔，其余沿用 meta.json，合计 {inclusive_hours:.3f} 小时。两种计量口径均排除排队空档。所有重复实验均在同一师生组合与单卡上完成；更换教师、放宽评分、延长轨迹、改变刷新间隔及能耗收益均未验证。所有错误分类均为自动归类。",
        "","## Phase 3 候选研究方向","",
        f"{decision} 在线生成占 E6 训练耗时的 {pct:.1f}%。",
        "",
        "候选假设为：放宽训练轨迹长度可以让教师示范更常覆盖最终答案，并提高蒸馏学生在固定验证集上的严格准确率。可先在同一批 200 道训练题上，以固定种子和解码设置，将 96-token 与 192-token 的完整教师轨迹作配对比较，记录输出末行可解析率、正确率、生成 token 与秒数。所有题均保留。若教师答案覆盖率提高，再用 E3 在相同题序、初始参数和更新步数下比较两种长度，保持验证解码为 512 token；记录每个种子的验证准确率和新增设备时间。若轨迹完成率改善而蒸馏仍不稳定，优先复核师生能力与种子差异。此设计只使用训练与验证数据，实际 token 和耗时单列。后续是否立项由用户决定。",
        "","## 交付索引","",
        "[验收复核](phase1_acceptance_review.md) · [冻结的计划](phase2_experiment_plan.yaml) · [测试锁](locks/test.json) · [全部实验](all_experiments.csv) · [分种子与聚合对照](method_comparison.csv) · [分阶段时间与显存](stage_timing_summary.csv) · [逐题变化与异常](error_analysis.jsonl) · [原始记录及检查点](runs/) · [诊断记录](runs/"+diagnosis.name+"/) · [图表](figures/)"]
    (PH/"phase2_report.md").write_text("\n".join(content)+"\n")
