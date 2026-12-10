# SVAMP 384-token 扩展评估

本目录使用父级 Phase 4 的推理与评分实现。seen 为原 200 题，new 为本次锁定的另一组 200 题。原数据、基座、适配器、历史预测与 GSM8K 验证回答均按清单中的绝对路径只读引用。

## 从已有结果离线复算

在本目录内运行以下命令，只使用 CPU 读取保存的文本、token IDs、金标和冻结评分器。

```bash
USE_TORCH=0 USE_TF=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 bash run analysis.py
python3 -B verify_delivery.py
```

svamp_predictions.jsonl.gz 的唯一键是 split、instance、id。每行保存新增 token IDs、回答、Answer 的精确规范值、两套评分、训练种子和权重 SHA。旧行保留原始 lock 和 source_instance，并附本次 audit_lock。新行的 lock 对应本次冻结协议。paired_question_ids.jsonl.gz 逐种子列出配对独对的题号。GSM8K 的逐题输入沿 model_checks.csv 的预测文件及哈希复用，参见本项目的 phase3ab_length384 审计。

## 原始运行命令

冻结操作只用于新建目录，本目录的锁已存在。以下是本次实际使用的入口。数据准备与复算不调用模型前向。

```bash
bash run freeze.py
python3 -B controller.py
```

controller 只在锁和文件哈希一致时进入设备工作进程。每个 96、96、8 题批次分别写入 batches 下的压缩文件。已提交的批次直接复用，全矩阵完成时入口直接返回。未完成的生成意向会触发停止。device_budget.jsonl 记录包含初始化的累计设备用时，events.jsonl 保存已激活权重、分批时间、显存及完整性校验。

