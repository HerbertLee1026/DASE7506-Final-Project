# OPD Ascend Phase 1 验收报告

五种方法均完成 8 条 smoke 和 200 条 pilot。每个 pilot 使用相同的 200 条训练题、一轮 25 步、每步 8 题。同一组 32 道验证题取自 GSM8K 官方训练集的固定留出区。官方测试集 1,319 道未用于选型或报告准确率。

## 数学、模型和训练闭环

固定形状、替换未来 token 的追加验证中，两模型前缀 logits 最大差值均为 0。公共输入的 22 个文件在训练后的 SHA-256、大小及修改时间与最初清单一致。[正确性与输入复核报告](correctness.md)

- 固定两个本地模型和 GSM8K 的 SHA-256。tokenizer 序列化内容、Token ID、特殊 token、chat template、模型输出宽度和 NPU BF16 前向均通过。PAD 151643 同时是停止符之一，按首个 EOS 截断后再通过位置构建 mask。
- 对真实前缀的 7 个有效位置做全词表检验。NPU FP32 reverse KL 与 CPU FP64 的绝对误差为 2.58e-07，logits 梯度最大绝对误差为 1.29e-07。两行首个被监督位置的预测 top-1 与仅输入前缀时一致。
- 基础测试覆盖 KL 方向、解析梯度、有限差分、label shift、prompt/padding/EOS mask、teacher 冻结、LoRA-only 参数更新、固定划分和严格答案提取。对 TRL 0.17.0 wheel 的原始 GKDTrainer.generalized_jsd_loss 静态方法单独执行，比较了 beta=1 时的值和梯度。完整 TRL Trainer 未用于训练。 [TRL 方法文档](https://huggingface.co/docs/trl/en/gkd_trainer)
- 所有 pilot 的 checkpoint 重新加载后固定探针 logits 最大差值均为 0。独立二步 OPD 与从第一步恢复后运行第二步的 adapter 最大绝对差值为 0，逐步 rollout 完全相同为 True，逐题预测完全相同为 True。

## 固定验证集结果

未训练 Student 为 0/32，Teacher 为 5/32。固定评分要求最终非空行使用 #### 数字，提取失败计错。

| 方法 | 正确 / 32 | 解析成功 | 达到 192 token | 有效训练 token | 平均 loss | 平均反向 KL |
|---|---:|---:|---:|---:|---:|---:|
| OPD | 0 / 32 | 0 | 22 | 18,558 | 0.1917 | 0.1917 |
| SFT | 14 / 32 | 23 | 4 | 25,567 | 0.5335 | 0.2421 |
| Offline Sequence KD | 0 / 32 | 0 | 24 | 18,706 | 0.6994 | 0.2359 |
| Offline Logit KD | 0 / 32 | 0 | 26 | 25,567 | 0.2090 | 0.2090 |
| Frozen Student KD | 0 / 32 | 0 | 20 | 18,541 | 0.1863 | 0.1863 |

平均 loss 和反向 KL 均按有效 token 加权。SFT 与 Sequence 的训练 loss 为交叉熵。不同方法使用不同长度的完成文本，训练 token 数随之变化。

OPD 有 22/32 个输出达到 192-token 上限，0/32 个通过答案解析。受生成预算、格式和小验证集影响，当前分数适合验收实验闭环，无法据此判断 OPD 的算法收益。

## 单逻辑设备资源和耗时

| 方法 | 离线准备秒 | 更新段 token/s | 含离线准备 token/s | 峰值分配 GiB | 峰值预留 GiB | 整次运行秒 | 芯片平均 AICore % |
|---|---:|---:|---:|---:|---:|---:|---:|
| OPD | 0.0 | 216.1 | 216.1 | 10.81 | 14.52 | 114.8 | 13.3 |
| SFT | 0.0 | 3229.4 | 3229.4 | 19.39 | 24.04 | 81.4 | 18.4 |
| Offline Sequence KD | 73.2 | 3911.8 | 240.0 | 10.55 | 14.10 | 107.8 | 23.2 |
| Offline Logit KD | 11.7 | 2158.0 | 1085.5 | 20.11 | 23.36 | 51.5 | 7.0 |
| Frozen Student KD | 76.6 | 3707.7 | 227.3 | 10.98 | 14.53 | 110.5 | 15.4 |

OPD 在线生成耗时 80.73 秒，教师前向 1.32 秒，学生前向及 loss 1.56 秒，反向及更新 2.17 秒。OPD 生成 200 条 rollout，复用 0 条，最大策略陈旧度 0 次更新。

更新段吞吐为有效训练 token 除以累计 step_seconds，含 OPD 当步生成。离线方法的预生成和目标缓存写入单计入 offline_preparation。整次耗时含准备、评估及检查点；SFT 额外承担未训练学生和教师两组基础评估。AICore 利用率为训练进程期间每约 4 秒采样的整芯片读数，含评估和准备阶段。峰值显存来自 torch 分配器。

## 交付

- OPD [原始记录](../runs/20261205T135113Z-opd-pilot-d34725f8) · [最终 LoRA 和优化器](../runs/20261205T135113Z-opd-pilot-d34725f8/checkpoint-25)
- SFT [原始记录](../runs/20261205T135321Z-sft-pilot-f7c2b744) · [最终 LoRA 和优化器](../runs/20261205T135321Z-sft-pilot-f7c2b744/checkpoint-25)
- Offline Sequence KD [原始记录](../runs/20261205T135454Z-sequence-pilot-998da8ec) · [最终 LoRA 和优化器](../runs/20261205T135454Z-sequence-pilot-998da8ec/checkpoint-25)
- Offline Logit KD [原始记录](../runs/20261205T135653Z-logit-pilot-4dddab86) · [最终 LoRA 和优化器](../runs/20261205T135653Z-logit-pilot-4dddab86/checkpoint-25)
- Frozen Student KD [原始记录](../runs/20261205T135756Z-frozen-pilot-b80d7fdb) · [最终 LoRA 和优化器](../runs/20261205T135756Z-frozen-pilot-b80d7fdb/checkpoint-25)

- [环境与依赖](environment.md) · [源码入口](../README.md) · [全部实验 CSV](../reports/phase1-results.csv)
- [基础测试原始输出](../reports/correctness-03.log) · [NPU 数值核验与设备 profiling](../runs/20261205T135956Z-numerics-c442922f) · [独立断点续训对照](../runs/20261205T140041Z-compare-resume-79219685)
- [模型、数据内容哈希与固定划分](../runs/20261205T134546Z-assets-26125202) · [后续配对实验配置](../configs/next-study.json)

## 下一阶段

保持本轮原始评分和结果。新一轮先对未训练 Student 与 Teacher 单独验证 512-token 预算的截断率、格式完成率和耗时，再锁定预算。建议首先只比较 OPD 与 Frozen Student KD，固定题目、更新预算、LoRA、loss 与解码规则，对三个采样种子做配对重复。每题保留正确性与解析状态；正式测试集在协议锁定后统一评估。
