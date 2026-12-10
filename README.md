# GSM8K 蒸馏到 SVAMP：Qwen2.5 在昇腾上的 OPD 实验

本仓库供课程项目组核查训练权重与复现实验。学生为 Qwen2.5-0.5B-Instruct，教师为 Qwen2.5-1.5B-Instruct。Phase 2 比较训练回答上限 96 与 384，评估均为最多 512 个新增 token。每个正式训练组使用 1,000 道题、125 次更新，结果固定取末步。

**先看 [最终报告](phase5_report.md) 和 [逐种子配对主表](tables/main_table.csv)。** 对新锁定的 200 道 SVAMP，E6-384 相对原学生在两个评分口径下分别提升 17.33 和 8.83 个百分点。与同长度的固定轨迹 E5-384 相比，差值为 1.83 和 2.67 个百分点，两个题号配对 95% 区间均包含零。

## 检查训练后的模型

[模型索引](models.csv) 列出全部 21 份第 125 步 LoRA 的组别、种子、相对目录、基座 revision 和文件 SHA-256。三个种子均为 42、123、2026。

| 训练组 | 适配器数量 | 目录示例 |
|---|---:|---|
| E2-SFT、E3 Sequence KD、E4 Offline Logit KD | 各 3 | [E2-SFT · 42](adapters/E2-0-42) |
| E5 固定学生轨迹，训练上限 96 / 384 | 各 3 | [E5-96 · 42](adapters/E5-96-42) · [E5-384 · 42](adapters/E5-384-42) |
| E6 在线 OPD，训练上限 96 / 384 | 各 3 | [E6-96 · 42](adapters/E6-96-42) · [E6-384 · 42](adapters/E6-384-42) |

在仓库根目录检查全部权重，第一条命令只需 Python 3.11+ 标准库。第二条在已有 PyTorch、Transformers、PEFT、safetensors 环境中，从本地原学生基座加载一个适配器，并与磁盘中全部适配器张量逐个比对。设置 QWEN_STUDENT 为你机器上该版本原始权重的目录。

```bash
python3 -B check_adapter.py
python3 -B check_adapter.py --instance E6-384-42 --base "$QWEN_STUDENT"
```

## 不使用模型或 NPU，复算报告主表

使用 Python 3.11+ 和 NumPy（原统计环境 2.2.6）。解压或克隆后，在仓库根目录运行：

```bash
python3 -B verify_package.py
python3 -B replay.py --out recomputed
python3 -B verify_package.py --compare recomputed
```

输入是 [4,600 份 GSM8K 开发回答](predictions/gsm8k_dev.jsonl.gz) 和 [5,800 份 SVAMP 回答](predictions/svamp.jsonl.gz)。脚本重新提取模型答案、核对 20,800 个评分判定并重建配对区间。GSM8K 500 道独立保留题继续封存；历史官方测试只引用原始汇总。

## 实验代码、日志与运行条件

- [Phase 1–4 源码与冻结配置](project_sources/) · [阶段报告](reports/) · [训练命令及 Git 版本](evidence/commands.csv) · [环境版本](project_sources/phase2_length384/20261209T091620Z-gsm8k/environment.json)。
- [21 组正式训练日志](evidence/formal_training.zip) 包括步数、loss、有效 token、时间、显存采样、原始轨迹或其来源引用。E4 复用同种子 E3 轨迹。[逐文件索引](evidence/training_artifact_index.csv) 同时给出原始与公开版哈希。[训练前长度探针](evidence/length_probe.zip)。
- [Phase 5 原复现说明](REPRODUCE_PHASE5.md) 记录原机执行顺序。公开版以环境变量占位符代替个人存储路径；各适配器配置的基座字段改为官方模型 ID，权重文件与原实验逐字节一致。[原材料与公开副本哈希对照](evidence/source_correspondence.csv)。移机从头训练需要准备本地基座、GSM8K 训练数据、原目录依赖和相应 Ascend/CANN 环境。精确复算表格可直接用上述 CPU 命令。
- 若需在已授权的单张昇腾卡重跑**开发验证或已见 SVAMP**，可用 `python3 -B review_inference.py --dataset gsm8k-dev --instance E6-384-42 --base "$QWEN_STUDENT" --out my_dev_run.jsonl`。输出逐题 token 与归档的一致性及两列得分，保留原 96+96+8 批布局。该便携入口复用原生成函数；异机数值一致性须以实际重跑为准。
- [失败及跳过记录](evidence/failure_register.csv) · [原始数据、基础模型与第三方代码来源](notices/README.md)。

原机训练和评估文件中的绝对路径适用于原平台。公开材料保留实验编号、模型和数据哈希、题号与顺序。完整基座、优化器续训状态、全词表 logits、运行缓存、私有评审表均未随仓库分发。

