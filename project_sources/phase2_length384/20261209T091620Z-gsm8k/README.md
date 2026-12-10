# Phase 2 训练轨迹上限 384

实验范围、数据、设备及路径见 config.json、config_diff.json、split.json、materials.csv 和 preflight.json。probe/ 保存教师和初始学生各 200 个独立回答；长度 96 的视图从同一份 384 上限的 token 串切出。正式训练顺序为 E6-42、E5-42、E6-123、E5-123、E6-2026、E5-2026，所有组均使用相同的 1,000 个训练 ID 和 200 个验证 ID。

每个 runs/ 子目录独立保存 effective.json（包含可复用的实际运行命令）、contexts.jsonl、generation_policies.jsonl、policy_updates.jsonl、steps.jsonl、timing.jsonl、npu.jsonl、训练检查点和 predictions.jsonl。训练验收还会记录 first_alignment、first_loss、first_gradient、first_step_passed 与 reload_outputs。E5 另存生成先于更新的冻结凭据，prefix_replay 对齐同种子不变初始策略的历史 96 前缀。验证预测只计重载确认后的一份。all_experiments.csv 的 correct、extracted 延续历史 strict 字段；按主指标和格式敏感性列比较请读 method_comparison.csv。时间口径见报告。

在本目录使用以下命令从已保存的证据离线重建报告。

```bash
bash run summarize.py
python3 -B report384.py
```

训练与探针使用已安装的软件栈和本地权重，单个逻辑设备 0。collect.py 仅在收到已提交的运行回执后重算汇总。正式验收仅接受六个通过技术检查的组。重算不需要官方测试集或封存集。
