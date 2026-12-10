> 此页记录 Phase 5 历史交付。当前公开版已补齐所有 21 份最终适配器，权重入口和便携命令见 [仓库首页](README.md)。

# OPD Phase 5 写作与复现材料

写报告请从 [最终报告](phase5_report.md) 和 [主表](tables/main_table.csv) 开始。每个随机种子、正确数分母和配对区间均已列出。[绝对成绩表](tables/absolute_scores.csv) 含 E0–E6 的实际覆盖、解析分母与新旧训练长度。

## 解压后复算

在解压目录 OPD_Phase5 内使用 Python 3.11 或 3.12 和已安装的 NumPy。统计参考环境为 NumPy 2.2.6。CPU 复算可在没有原项目路径、模型和 NPU 的机器上执行。下列命令分别检验包成员哈希、从回答重建表格、对照交付表。

```bash
python3 -B verify_package.py
python3 -B replay.py --out recomputed
python3 -B verify_package.py --compare recomputed
```

输出为 main_table.csv、absolute_scores.csv、replay_receipt.json。每条记录以题集、模型方法、训练上限、种子、题号定位。重复使用同一 E0 时，题目自助法对所有训练种子共享同一组抽样索引。平均数行的正确题数允许小数，分母是每种子的 200 题。GSM8K_holdout 行的 observed_questions=0 表示未评，成绩栏 NA。

## 实验执行顺序和边界

| 顺序 | 原项目运行及用途 | 可核对的配置与命令 |
|---|---|---|
| 1 | Phase 2 历史基线与 96-token 正式训练。E3 的教师示范由 E4 共用；E5 与 E6 分别使用固定和在线学生轨迹。 | project_sources/phase2/phase2_experiment_plan.yaml；evidence/commands.csv 中逐训练运行的 cwd、完整命令、Git。evidence/archived_source_versions.csv 可按 run ID 找回当次 engine、common、Phase 1 核心源码及变体。 |
| 2 | 原 3A 固定模板、评分、验证行号和 96+96+8 批布局，原 3B 留存盲审材料。 | project_sources/phase3a/20261207T123632Z-gsm8k/protocol.lock.yaml。原评估调度入口为在该目录执行 python3 -B budget.py formal。|
| 3 | 384 扩展在同一学生基座上从初始 LoRA 开始，先做同一训练题前 96 与全 384 探针，再依次训练 E6/E5，种子 42、123、2026。第 125 步保存并复核。 | project_sources/phase2_length384/20261209T091620Z-gsm8k/ 下有 config.json、split.json、config_diff.json、train384.py、环境和逐作业 effective.json。实际训练命令逐条在 evidence/commands.csv。 |
| 4 | 3A/3B 从已有 token、文本和训练轨迹作离线对账。 | 原目录 phase3ab_length384/20261209T125827Z-gsm8k，命令 bash reproduce.sh。评分和报告源码有随包快照。|
| 5 | Phase 4 先复核已见 SVAMP 成绩，再锁定新样本及模型；旧预测直接复用，生成只发生在缺少的模型×样本组合。 | 原目录 phase4_generalization/20261209T131837Z-svamp384，冻结 bash run freeze.py，评估 python3 -B controller.py，离线复算 bash run analysis.py。旧 200 题的首次设备入口见 commands.csv。两个 Phase 4 目录均附有 plan.yaml、lock.json。 |
| 6 | Phase 5 从归档重建成绩。 | 使用上面的 CPU 命令，先读报告的证据状态，再引用对应主表行。封存集本次持续封存。 |

### 原训练和推理环境

原项目根目录为 ${OPD_PROJECT}。project_sources 保留原项目相对层级，原脚本依赖已有项目的单卡运行时、数据、Git 仓库、历史训练轨迹和引用的运行目录。完整设备栈在 project_sources/phase2_length384/20261209T091620Z-gsm8k/environment.json，覆盖 Python、torch、torch_npu、驱动、CANN、Transformers、PEFT、NumPy 和 Git。Python overlay 版本在 project_sources/configs/overlay-lock.txt。基础权重、tokenizer、GSM8K train 和 SVAMP 的 SHA 见 evidence/input_hashes.csv 与 evidence/weight_index.csv。

若在原实验机的全新个人实验目录复现 384 的设备运行，可按下面顺序调用原入口。fresh 为已有项目 phase2_length384 下一个尚不存在的目录。启动器依赖相对层级；报告复算不需要执行这些设备命令。单作业命令中的输出路径是历史凭据，复跑请由 controller 分配新运行 ID。

```bash
set -eu
project=${OPD_PROJECT}
original="$project/phase2_length384/20261209T091620Z-gsm8k"
fresh=$(mktemp -d "$project/phase2_length384/reproduction-XXXXXXXX")
cp "$original"/*.py "$original/run" "$fresh/"
cd "$fresh"
bash run prepare.py
timeout 3600 bash run probe.py > probe.log 2>&1 &
probe_process=$!
python3 -B controller.py --probe-timeout-pid "$probe_process"
wait "$probe_process"
bash run summarize.py
python3 -B report384.py
```

同一批新 SVAMP 的正式一次性评估已完成；组员复算 Phase 4 使用预测文件即可。训练和评估命令是已执行流程的溯源，本次交付核验只在 CPU 上运行。旧运行中的数据位置和部分优化器状态依赖实验机，异机 GPU/NPU 数值重现未验证。

### 权重、数据与归档清单

- adapters 目录内含新 E5-384、E6-384 的 6 份 step-125 PEFT 权重及配置，可直接从本地基座加载。旧 96 适配器和两个基础模型以原机路径、revision 和 SHA-256 索引。基础模型与全词表 logits 均不需进入写作包。
- predictions/gsm8k_dev.jsonl.gz 含 23 个实例在冻结的 200 道 GSM8K 验证题上的 4,600 条回答。保留新增 token IDs、原始回答、题目、原金标、两种主表评分和旧 strict；evidence/prediction_sources.csv 可定位每份原文件。
- predictions/svamp.jsonl.gz 为 Phase 4 成品压缩文件的逐字节副本。SVAMP_seen 含 3,200 条回答，SVAMP_new 含 2,600 条，均以 split、instance、id 区分。inputs/order.json 保存三个已评题集的题号与顺序。inputs/SVAMP.json 为原评估使用的本地数据副本。
- scorers 包含历史归档中便携的冻结评分实现。服务器原评分源码及后续勘误的补丁另附在 project_sources 下，主表复算使用冻结版本。GSM8K 官方测试只保留原汇总引文；没有打包测试或封存集的逐题记录、私有盲审映射或模型缓存。
- evidence/failure_register.csv 区分恢复过的执行故障、已通过的核查和未执行项。SHA256SUMS 供接收后检验。
