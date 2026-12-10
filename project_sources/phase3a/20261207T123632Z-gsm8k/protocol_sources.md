# 评分与协议一手来源

Phase 2 实际评分为本地 opd/data.py 的 answer，Phase 1 commit 8c0396971e0ab7ac58a18b1c61950e5dac38ed2b，SHA-256 bca3f50ffbac6c3a8ce9c0a8bd320462f19599083eaef7270c0aa31a72e65d43。历史代码用 Decimal 规范化严格末行的预测和金标。各次 Phase 2 Git、命令、源码的逐 commit 对账见 inventory.csv 和原 meta.json。历史并未使用 harness 或 OpenAI 评分库。当前复核解释器中的 harness 软件包为「未安装」。

原始 GSM8K 仓库固定在 3101c7d5072418e28b9008a6636bde82a006892c。原代码的 extract_answer 在全文取首个符合正则的标记，删除逗号；is_correct 对完整标准解答作相同提取并比较字符串。代码没有末行约束、数值化或分数化。正式主列逐题调用这两个原函数。

EleutherAI 本次参考 commit d6de81643928d653435c431bae19945d41d32520，pyproject 声明发行开发版本 0.4.14.dev0。任务 gsm8k 的 metadata.version 为 3.0。任务 YAML 指定 main、test、5-shot、训练集示例、单次生成，Question/Answer 模板，贪心，temperature 0.0，until 为 Question:、</s>、<|im_end|>。未查到该 YAML 对 max_gen_toks 的显式赋值。两个过滤器均先 regex 再 take_first；前者选首个 #### 数串，后者 group_select=-1 选靠后的数字或标点候选。exact_match 依次清逗号、美元符号、至最后一个 #### 空格的前缀、末尾句点，忽略大小写，保留其余标点。doc_to_target 提供完整标准答案。项目与历史均未启动 harness CLI，未使用 YAML 提示/stop 或命令行覆盖。两列只代表同文本按该过滤器重评分。

合成和验证交叉运行直接执行了固定源码中的 RegexFilter、TakeFirstFilter、exact_match_fn 和 exact_match_hf_evaluate 定义，及项目历史 answer 和完整 GSM8K 原模块。独立调用器保留上游定义与函数体，将插件注册装饰器接到空注册器，未初始化完整评测框架。命令为 bash run scorer_tests/check.py。逐例预期及交叉结果在 scorer_tests/，验证上每题均再次对照。

## Qwen 发布表逐项核查

| 字段 | 官方榜单证据等级及内容 | 本项目 |
|---|---|---|
| 权重家族与标称规模 | 来源明确，博客的 Qwen2.5-0.5B/1.5B-Instruct 对应 49.6%、73.2%；技术报告 v2 也列相同数字。具体评测文件哈希未知 | 本地两个原模型，实际 revision 与 SHA 在 weight_revisions.csv |
| 数据 | 来源明确为 GSM8K。该表使用的数据文件版本、子集 ID 和分母未知 | 官方历史 test 1,319；本次 train 划分的固定 validation 200 |
| shot | 仅有官方仓库讨论对指令模型 GSM8K 使用 0-shot 的说明，博客里的 base 模型配置不能外推 | 0-shot，无示例 |
| system/user prompt | 未知 | 锁中的英文系统指令及原题 |
| chat template | 榜单精确模板和模板版本未知 | 本地 tokenizer 的完整模板及其 SHA 已锁定 |
| 解码 | 榜单逐项采样参数和 seed 未知 | greedy，1 beam，BF16，batch 96 |
| 长度 | 榜单上限未知 | 最多新增 512 token |
| 停止 | 榜单 stop 字符串、EOS 和清理顺序未知 | 两个 EOS ID，无字符串停止 |
| 提取与比较 | 榜单评分代码/容差未知 | 五列，GSM8K 原始字符串规则为主 |
| 后端 | 榜单推理软件、硬件、精度、batch 等未知 | Ascend、eager、Transformers 4.51.3 |

公开数字仅提供背景。现有来源无法把该差距按某一 prompt、评分规则或后端单独归因。

| 本地 sources 文件 | 一手来源 | SHA-256 |
|---|---|---|
| gsm_original.py | [gsm_original.py](https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/dataset.py) | `c22b81bccaaebfd1123be296e8b3c3dca3ddc704c46b70bf4a50603bb627e197` |
| lm_eval__tasks__gsm8k__gsm8k.yaml | [lm_eval__tasks__gsm8k__gsm8k.yaml](https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/d6de81643928d653435c431bae19945d41d32520/lm_eval/tasks/gsm8k/gsm8k.yaml) | `82eb1780b263bc040729032b3e076990c7933f42163c91e359f38820dd1d8833` |
| lm_eval__filters__extraction.py | [lm_eval__filters__extraction.py](https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/d6de81643928d653435c431bae19945d41d32520/lm_eval/filters/extraction.py) | `eb976bb36d5d3e93faafe6d065678e24b4474e78cd4fce1e730e2b8f49b9fda0` |
| lm_eval__filters__selection.py | [lm_eval__filters__selection.py](https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/d6de81643928d653435c431bae19945d41d32520/lm_eval/filters/selection.py) | `5f8264dce91dd1282b84487d703e7e2bb11bef5fd6c93f91b4e51342a4fb76ab` |
| lm_eval__api__filter.py | [lm_eval__api__filter.py](https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/d6de81643928d653435c431bae19945d41d32520/lm_eval/api/filter.py) | `e174744a3ecaff78af34a60d6074bc8945801da50c6028d58f464cb2866c7dfe` |
| lm_eval__api__metrics.py | [lm_eval__api__metrics.py](https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/d6de81643928d653435c431bae19945d41d32520/lm_eval/api/metrics.py) | `f4794761c3f53fc036336e79c65dca355ea26a8d4cb00b27155ea2ab4846dbb2` |
| pyproject.toml | [pyproject.toml](https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/d6de81643928d653435c431bae19945d41d32520/pyproject.toml) | `88b654cba602d6d1bd2ed8cd164f960ebfe325344430345d83e7be0c4a1e72e1` |
| lm_eval____init__.py | [lm_eval____init__.py](https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/d6de81643928d653435c431bae19945d41d32520/lm_eval/__init__.py) | `e09b8004f0b93ad0153b348e02b73582f5b9319a481f0efd9fb96b9e7d245a54` |
| qwen-blog.html | [qwen-blog.html](https://qwenlm.github.io/blog/qwen2.5-llm/) | `0d5651d2c4e49d3dd58c3988127d04a14e787cda9d7f9e4881e1f6a4d3f44fef` |
| qwen-discussion.html | [qwen-discussion.html](https://github.com/QwenLM/Qwen3/discussions/978) | `3956edd619d9cfa0273a8d5b4b2a2f9e42e9bb9c6f888f7c6410c7a27bbd6fbb` |
| technical-report.html | [technical-report.html](https://arxiv.org/html/2412.15115v2) | `fc70571bcd32fb9e34121a4fbe74e7bcfd6563076b0c10250812868862351a61` |
