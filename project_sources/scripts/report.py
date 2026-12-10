"""Render Phase 1 acceptance from five explicitly selected, completed pilot runs."""
import argparse
from pathlib import Path

from opd.record import ROOT
from scripts.summarize import get,records,summarize

NAMES={"opd":"OPD","sft":"SFT","sequence":"Offline Sequence KD","logit":"Offline Logit KD","frozen":"Frozen Student KD"}


def link(path,label):
    return f"[{label}](../{path.relative_to(ROOT)})"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pilots",nargs=5,type=Path,required=True)
    p.add_argument("--numerics",type=Path,required=True)
    p.add_argument("--resume-check",type=Path,required=True)
    p.add_argument("--tests",type=Path,required=True)
    p.add_argument("--csv",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    files={get(f/"result.json")["method"]:f.resolve() for f in a.pilots}
    if files.keys()!=NAMES.keys():
        p.error("Select one pilot for each method")
    inputs=[get(f/"inputs.json") for f in files.values()]
    for key in ["train","validation","manifest_sha256","source_split_sha256"]:
        assert all(x[key]==inputs[0][key] for x in inputs)
    assert all(get(f/"meta.json")["status"]=="passed" for f in files.values())
    rows={k:summarize(f) for k,f in files.items()}
    assert all(r["planned_steps"]==r["steps"] and r["n_train"]==200 for r in rows.values())
    o=rows["opd"]
    result=get(files["opd"]/"result.json")
    base=get(files["sft"]/"base-evaluation.json")
    numerics=get(a.numerics/"numerics.json")
    comp=get(a.resume_check/"comparison.json")
    table=["| 方法 | 正确 / 32 | 解析成功 | 达到 192 token | 有效训练 token | 平均 loss | 平均反向 KL |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    perf=["| 方法 | 离线准备秒 | 更新段 token/s | 含离线准备 token/s | 峰值分配 GiB | 峰值预留 GiB | 整次运行秒 | 芯片平均 AICore % |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    ckpts=[]
    for k,name in NAMES.items():
        r=rows[k]
        table.append(f"| {name} | {r['valid_correct']} / 32 | {r['parsed']} | {r['hit_eval_cap']} | {r['tokens']:,} | {r['loss']:.4f} | {r['reverse_kl']:.4f} |")
        prep=get(files[k]/"result.json")["stage_seconds"].get("offline_preparation",0.)
        inclusive=r["tokens"]/(r["train_step_s"]+prep)
        perf.append(f"| {name} | {prep:.1f} | {r['train_tokens_s']:.1f} | {inclusive:.1f} | {r['allocated_gib']:.2f} | {r['reserved_gib']:.2f} | {r['wall_s']:.1f} | {r['chip0_mean_util_pct']:.1f} |")
        ckpts.append(f"- {name} {link(files[k], '原始记录')} · {link(Path(r['checkpoint']), '最终 LoRA 和优化器')}")
    t=result["stage_seconds"]
    lines=["# OPD Ascend Phase 1 验收报告","",
        f"五种方法均完成 8 条 smoke 和 200 条 pilot。每个 pilot 使用相同的 200 条训练题、一轮 25 步、每步 8 题。同一组 32 道验证题取自 GSM8K 官方训练集的固定留出区。官方测试集 1,319 道未用于选型或报告准确率。",
        "","## 数学、模型和训练闭环","",
        "- 固定两个本地模型和 GSM8K 的 SHA-256。tokenizer 序列化内容、Token ID、特殊 token、chat template、模型输出宽度和 NPU BF16 前向均通过。PAD 151643 同时是停止符之一，按首个 EOS 截断后再通过位置构建 mask。",
        f"- 对真实前缀的 {numerics['valid_tokens']} 个有效位置做全词表检验。NPU FP32 reverse KL 与 CPU FP64 的绝对误差为 {numerics['loss_abs_delta']:.3g}，logits 梯度最大绝对误差为 {numerics['gradient_abs_max']:.3g}。两行首个被监督位置的预测 top-1 与仅输入前缀时一致。",
        "- 基础测试覆盖 KL 方向、解析梯度、有限差分、label shift、prompt/padding/EOS mask、teacher 冻结、LoRA-only 参数更新、固定划分和严格答案提取。对 TRL 0.17.0 wheel 的原始 GKDTrainer.generalized_jsd_loss 静态方法单独执行，比较了 beta=1 时的值和梯度。完整 TRL Trainer 未用于训练。 [TRL 方法文档](https://huggingface.co/docs/trl/en/gkd_trainer)",
        f"- 所有 pilot 的 checkpoint 重新加载后固定探针 logits 最大差值均为 {max(r['reload_error'] for r in rows.values()):g}。独立二步 OPD 与从第一步恢复后运行第二步的 adapter 最大绝对差值为 {comp['adapter_max_abs_delta']:.3g}，逐步 rollout 完全相同为 {comp['identical_rollouts']}，逐题预测完全相同为 {comp['eval_identical']}。",
        "","## 固定验证集结果","",
        f"未训练 Student 为 {base['student']['correct']}/32，Teacher 为 {base['teacher']['correct']}/32。固定评分要求最终非空行使用 #### 数字，提取失败计错。",
        "",*table,"","平均 loss 和反向 KL 均按有效 token 加权。SFT 与 Sequence 的训练 loss 为交叉熵。不同方法使用不同长度的完成文本，训练 token 数随之变化。",
        "",f"OPD 有 {o['hit_eval_cap']}/32 个输出达到 192-token 上限，{o['parsed']}/32 个通过答案解析。受生成预算、格式和小验证集影响，当前分数适合验收实验闭环，无法据此判断 OPD 的算法收益。",
        "","## 单逻辑设备资源和耗时","",*perf,"",
        f"OPD 在线生成耗时 {t['rollout']:.2f} 秒，教师前向 {t['teacher']:.2f} 秒，学生前向及 loss {t['student_and_loss']:.2f} 秒，反向及更新 {t['backward_update']:.2f} 秒。OPD 生成 {o['rollout_generations']} 条 rollout，复用 {o['rollout_cache_uses']} 条，最大策略陈旧度 {o['max_policy_age']} 次更新。",
        "","更新段吞吐为有效训练 token 除以累计 step_seconds，含 OPD 当步生成。离线方法的预生成和目标缓存写入单计入 offline_preparation。整次耗时含准备、评估及检查点；SFT 额外承担未训练学生和教师两组基础评估。AICore 利用率为训练进程期间每约 4 秒采样的整芯片读数，含评估和准备阶段。峰值显存来自 torch 分配器。",
        "","## 交付","",*ckpts,"",
        "- [环境与依赖](environment.md) · [源码入口](../README.md) · "+link(a.csv.resolve(),"全部实验 CSV"),
        "- "+link(a.tests.resolve(),"基础测试原始输出")+" · "+link(a.numerics.resolve(),"NPU 数值核验与设备 profiling")+" · "+link(a.resume_check.resolve(),"独立断点续训对照"),
        "- "+link(ROOT/"runs"/inputs[0]["assets"],"模型、数据内容哈希与固定划分")+" · [后续配对实验配置](../configs/next-study.json)","",
        "## 下一阶段","",
        "保持本轮原始评分和结果。新一轮先对未训练 Student 与 Teacher 单独验证 512-token 预算的截断率、格式完成率和耗时，再锁定预算。建议首先只比较 OPD 与 Frozen Student KD，固定题目、更新预算、LoRA、loss 与解码规则，对三个采样种子做配对重复。每题保留正确性与解析状态；正式测试集在协议锁定后统一评估。"]
    with a.out.open("x") as file:
        file.write("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
