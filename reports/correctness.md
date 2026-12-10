# 正确性与可复现性验收

| 验证 | 实际观察 |
|---|---|
| 基础测试 | 5/5 通过。含 CPU 上真实微型 Qwen + PEFT 单步，仅 LoRA 参数更新，teacher 所有权重逐张量保持一致。反向 KL 同时对照解析梯度、有限差分和 TRL 静态方法。 |
| Token 与 mask | 单独覆盖不同长度 prompt、首个回答 token 的 label shift、右填充、EOS 与 PAD 共用 ID、重复 EOS 及无 EOS 的长度截断。 |
| 真实 NPU KL | 从两题取 7 个位置，每位置使用全 151,936 个 logits。损失为 1.2647558451，CPU FP64 参考为 1.2647555873。绝对差 2.58×10⁻⁷，梯度最大绝对差 1.29×10⁻⁷。 |
| 真实 NPU 因果性 | 保持相同批形状，替换 prompt 后全部 token，两模型最后一个 prompt 位置的全词表 logits 最大差值均为 0。改变批形状、单独运行 prompt 时，两个探针的 top-1 均一致，BF16 logits 的最大绝对差达到 0.5723。 |
| Rollout 与恢复 | 从第 1 步恢复并完成第 2 步，与另一次从头连续运行两步逐题对照。两个批次的所有 rollout token 完全相同，最终 LoRA 张量逐项最大差为 0，8 道验证题输出一致。 |
| Pilot 检查点 | 五种方法的第 25 步均已保存 adapter 和 optimizer。每个实验在新的 student 实例中加载 adapter，在新的 optimizer 中恢复状态，并用同一 probe 验证 logits 最大差为 0。 |
| 共享输入 | 训练后再次读取 22 个输入文件，重新计算 SHA-256，并检查大小与修改时间，差异清单为空。 |

首次设备采样的默认 profiler 调度在结束时提示解析可能不完整。复核时改为显式单步采样，并保存原始 host/device trace。该采样没有预热，用于核验算子活动。验收报告的耗时和利用率来自正式 pilot 的同步计时和 npu-smi 独立采样。此次修改只涉及复核脚本的采样调度和因果性测试。

[基础测试原始日志](correctness-03.log) · [最终数值检验及原始 profiling](../runs/20261205T140104Z-numerics-27c4fffc) · [断点对照](../runs/20261205T140041Z-compare-resume-79219685/comparison.json) · [公共输入复核](../runs/20261205T140002Z-input-integrity-04af14d2/verification.json)
