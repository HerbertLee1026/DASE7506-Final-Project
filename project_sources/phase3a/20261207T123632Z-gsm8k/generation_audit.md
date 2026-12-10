# 输入、加载及数值审计

历史来源为 Git 固定的 opd/model.py、opd/data.py、phase2/engine.py 和各次 meta.json。协议采用相同系统消息、tokenizer、手工左 padding、上下文长度、贪心和批次边界。唯一正式入口为 budget.py formal，再由 device.py 的 formal 函数进行只读推理。预先锁定的七类基础与训练方法共 17 个实例。

| 字段 | Phase 2 实值 | Phase 3A 实值与检验 |
|---|---|---|
| 角色和模板 | system 指令为 Solve the math problem step by step. End with a separate line in the form #### <number>.，单条 user 原题，加 assistant 前缀 | 完全相同，两端 tokenizer 的完整词表、模板和实际 IDs 一致。规则未读取金标来构造消息 |
| 示范 | 0-shot，无示例 | 0-shot，同题面。从第一次模板渲染的文本用 add_special_tokens=False 编码，与实际 input IDs 相等；实测三个角色起始标记各一次 |
| BOS、EOS、PAD | tokenizer 无独立 BOS；词表中 EOT/PAD 为 151643，IM_END 为 151645 | 采样器所用 EOS 列表 [151645, 151643]，PAD 151643。模板内消息分隔符保留 |
| 上下文 | 用最长题宽度左补齐，无输入端截断 | 模型 max_position_embeddings=32768，每批断言真实张量宽度加 512 在范围内。语料内最短/最长准确值可从 rows/ 重算 |
| mask 与位置 | 真实输入为 1，左填充为 0，库负责构造生成位置 | 单题及混长批以 forward pre-hook 采集实际 position_ids，每题有效位置为从 0 开始的连续整数。完整张量、角色、模板和生成起点见 rows/development.jsonl |
| 切片 | result[:, padded_width:] | 断言生成返回的张量前缀逐 token 等于实际 padded input，按整批宽度切，再逐行在首个 EOS 处保留并截断。与历史 helper 同一混长输入得到的所有 token 一致 |
| 解码 | 构造 GenerationConfig，贪心、1 beam、max_new_tokens=512、无字符串 stop，KV cache 开启 | 完全相同。temperature=1、top_p=1、top_k=50（贪心时不采样），repetition_penalty=1。原模型 generation_config 中采样默认值未用于本实验 |
| 终止 | EOS 或 512，skip_special_tokens=True | 保存终止符仍在的原文和移除特殊 token 的评分原文。字符串 stop 为空。开发样本还保存整批尾部 PAD；正式记录按行保存到首 EOS。终止位置不判定语义完成 |
| 批大小与模型状态 | 正式 96、96、8；训练组验证沿用训练结束模型，另做重载校验 | 每个实例从干净本地基座加载；不合并，eval 和 inference_mode。固定验证题 ID 及三个批次不变 |

设备 Ascend910_9382，板卡 5、chip 0、逻辑 0，单设备使用。CANN /usr/local/Ascend/cann-9.1.0，驱动 Version=25.5.2。torch 2.12.0+cpu、torch_npu 2.12.0、Transformers 4.51.3、PEFT 0.15.2。BF16 eager 前向。历史模板和源文件 SHA 见 inventory.csv。

## 单题与混长批的贪心探针

两题来自固定开发集前六题的最短、最长输入。每种基座分别生成单题、两题混批，并用历史 helper 重复两题混批；共 12 条新生成。首分叉以新增 token 从 0 起编号。

| 实例 | GSM8K train 行号 | 单题 vs 混长批 |
|---|---:|---|
| E0-42 | 1663 | 完全相同 |
| E0-42 | 6911 | 首个分叉位 1，混长与单题 top-1 分差 0.125 / 0.000，top-5 交集 100%，logits 最大和平均绝对差 0.34375 / 0.05608 |
| E1-42 | 1663 | 完全相同 |
| E1-42 | 6911 | 首个分叉位 117，混长与单题 top-1 分差 0.250 / 0.000，top-5 交集 100%，logits 最大和平均绝对差 0.45312 / 0.06969 |

两处实际分叉发生在完全相同的此前 token 序列上；两个胜出 token 在另一布局都位于前两名，单题布局出现并列最高分。保留此可复现的批形状敏感性。正式实验沿用历史布局。无证据要求更换 prompt、stop、padding 或算子。此探针不把漂移定位到某一个 NPU 内核。

## 权重与同卡重载

权重与 Phase 2 测试锁核对。两原模型无适配器。15 个最终步适配器检查 base、seed、末步、rank、alpha、q/v、逐键形状、逐元素参数相等、激活列表和 merged 标记；缺失/额外适配器键均为 0。对两条固定前缀的最后有效位置，34 组重复与重载最大绝对差为 0。禁用适配器恢复裸基座；启用后 30 个位置全部有非零差异，启用相对裸基座的最大绝对差在 5.688 至 9.516。有限值、top-1、top-5、完整向量摘要及 position 见 numerics.jsonl。未安排 CPU FP32 整模前向，跨后端数值未验证。

开发探针已通过。没有对输入或评分实施事后修复。首次探针启动因诊断日志的重复 Python 关键字在解析阶段退出，已修复该日志字段；未产生前向或回答，原始 stderr 与时间保留。

最小复核可直接读取 receipts/batch_probe.jsonl，按 row 与 layout 连接 rows/development.jsonl，比较 input_ids、mask、positions、input_width 及 token_ids 的首个不等位置。常规离线复算命令见 README.md。
