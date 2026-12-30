# SmolLM3 在 4k 预训练结束时的长上下文基线

SmolLM3 第三阶段的 4k 检查点在 [NVIDIA RULER 长上下文基准](https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a)
上几乎没有得分，8k 的 13 项任务宏平均为 **0.0769%**，
16k、32k 和 64k 均为 **0.0000%**。
唯一得分来自 8k 问答任务 `qa_1`，一条重复输出包含参考答案 `Norman`。
在相同数据上，完成长上下文扩展的归档模型在 64k 仍有 66.9408% 的宏平均。

## 4k 检查点如何处理长输入

基线 `smollm3_stage3_4720000` 对应第三阶段第 4,720,000 步，尚未接受长上下文扩展训练。
评估保留原始权重和旋转位置编码（Rotary Position Embedding，RoPE）的基数
`rope_theta=50000.0`，并保留 `no_rope_layer_interval=4`。
加载时只将 `max_position_embeddings` 从 4,096 调至 65,536。
这个设置允许模型读取更长的提示，超出预训练窗口的位置仍按原始基数外推。

- 基线版本为 `HuggingFaceTB/SmolLM3-3B-checkpoints@20e7817e636d6b1f63cffbee0f384721b1f4bb67`。
- 归档版本为 `HuggingFaceTB/SmolLM3-3B-Base@d78a42f79198603e614095753484a04c10c2b940`。
- 数据版本为 `Erstin/ruler-smollm3-8k-64k-n100@4014223e960ffc67a70877cc7b0ebebda133abed`。

每个长度包含 13 个任务，每个任务有 100 条样本。1k 表示 1,024 个词元。
四个长度依次对应 8,192、16,384、32,768 和 65,536 个词元，长度预算包含生成部分。
基线使用协议 3，严格核对分词器，按贪心策略解码。
评估器关闭模型默认生成参数，遇到第一个序列结束标记就截断输出。
作业 `3801485` 完成 52/52 个单元，得到 5,200/5,200 条唯一预测，执行错误为 0。
全部 52 项得分与 NVIDIA `evaluate.py` 的结果一致。

## 四个长度的宏平均相差多少

表 1 对比基线和归档模型 SmolLM3-3B-Base。
归档模型的原生窗口为 65,536 个词元，RoPE 基数为 5,000,000。
两次评估的数据版本、分词器、贪心解码策略和评分器相同。
基线采用协议 3，归档结果采用协议 1。
两次运行的权重、位置编码基数和评估协议均有差异，因此表中差值只作描述性比较。

| 长度 | 4k 基线（协议 3） | 扩展后归档模型（协议 1） | 归档减基线（百分点） |
| :-- | --: | --: | --: |
| 8k | 0.0769% | 82.6323% | 82.5554 |
| 16k | 0.0000% | 79.5015% | 79.5015 |
| 32k | 0.0000% | 74.0654% | 74.0654 |
| 64k | 0.0000% | 66.9408% | 66.9408 |

<sub>表 1　每个长度的宏平均等于 13 项任务分数之和除以 13。差值按未舍入的宏平均计算，四个长度中以 8k 的差值最大。</sub>

图 1 左侧给出表 1 的两条曲线，点上方标出宏平均。
基线在 8k 的分数与零很接近，在图中与其他三个点几乎等高。
右侧热图只显示基线，使用同一百分制标尺。
8k 的 `qa_1` 比其他格高 1 个百分点，颜色差异很小。
单元格内的数字和表 2 给出逐项读数。

![SmolLM3 在四种长度下的宏平均和 4k 基线的 52 个任务分数](smollm3_stage3_4k_baseline.png)

<sub>图 1　两组曲线按任务等权平均。基线以原始 RoPE 基数 50,000 外推时，52 个单元中只有一个单元得分。[下载矢量图](smollm3_stage3_4k_baseline.pdf)</sub>

## 逐项得分与唯一一次命中

| 任务 | 8k | 16k | 32k | 64k |
| :-- | --: | --: | --: | --: |
| `niah_single_1` | 0.00% | 0.00% | 0.00% | 0.00% |
| `niah_single_2` | 0.00% | 0.00% | 0.00% | 0.00% |
| `niah_single_3` | 0.00% | 0.00% | 0.00% | 0.00% |
| `niah_multikey_1` | 0.00% | 0.00% | 0.00% | 0.00% |
| `niah_multikey_2` | 0.00% | 0.00% | 0.00% | 0.00% |
| `niah_multikey_3` | 0.00% | 0.00% | 0.00% | 0.00% |
| `niah_multivalue` | 0.00% | 0.00% | 0.00% | 0.00% |
| `niah_multiquery` | 0.00% | 0.00% | 0.00% | 0.00% |
| `vt` | 0.00% | 0.00% | 0.00% | 0.00% |
| `cwe` | 0.00% | 0.00% | 0.00% | 0.00% |
| `fwe` | 0.00% | 0.00% | 0.00% | 0.00% |
| `qa_1` | 1.00% | 0.00% | 0.00% | 0.00% |
| `qa_2` | 0.00% | 0.00% | 0.00% | 0.00% |

<sub>表 2　任务名沿用原始分数表的列名，每格统计 100 条预测。8k 的 1.00% 除以 13 后得到 0.0769%，其余三个长度的任务分数均为零。</sub>

问答评分器只要在预测中找到任一参考答案就记为命中，匹配时忽略大小写。
8k 的 `qa_1` 中，索引 54 的原始输出含有 `the Norman, the Norman, and the Norman`。
这条输出反复出现参考词，单次命中不足以证明模型能从上下文中稳定提取答案。
16k 的变量追踪任务 `vt` 在索引 0 处以 `1. The. The. The. The. The.` 开头。
按原始大小写逐条检索，5,200 条预测中有 613 条包含 `The. The. The.`，每条最多计一次。

## 空回答集中在 64k 的两个问答任务

NVIDIA 评分器清理首尾空白和控制字符后，四个长度的空回答数依次为 0、0、1 和 181。
32k 的 `qa_2` 有 1 条原始空串。64k 的 `qa_1` 有 99 条、`qa_2` 有 82 条仅含空白字符。
这 182 条记录均参与评分。即使在没有空回答的 16k，所有任务也都得零分。
这些输出表明，4k 基线在原始 RoPE 基数下的长上下文外推失效。
本次评估没有在相同权重和协议下单独改变基数，无法量化基数本身的影响。

## 用保存的分数复现图 1

[原始分数表](summary.csv)和[最终检查点分数表](final_table.csv)保留完整精度。
[最终结果简表](final_table.md)和[自动评估报告](report.md)按两位小数显示宏平均。
因此，两份简表都将 8k 的 0.0769% 显示为 0.08%。
在仓库根目录运行以下 Bash 命令，使用评估环境中的 Python 及 Arial 或 Helvetica 字体。
命令读取本次和归档运行的分数表，无需加载权重或生成预测。

```bash
export RULER_ROOT=/scratch/jhu/sma76/ext-kang/ruler_work
export PATH="$RULER_ROOT/venv-eval/bin:$PATH"
run=.orchestrator/runs/20261230_015137_smollm3-stage3-4k-baseline
archive=.orchestrator/runs/20261229_203357_ruler-eval-smollm3
caption='Each point averages 13 tasks. With native extrapolation (rope_theta = 50,000), Stage 3 scores only on qa_1 at 8k (1%).'
caption+=$'\nStage 3 uses protocol 3. The archived extended model uses protocol 1, so this comparison is descriptive.'
python scripts/ruler/plot_ruler.py --mode comparison \
    --input "$run/evaluation/summary.csv" \
    --reference_csv "$archive/evaluation/summary.csv" \
    --label 'Stage 3 (4k)' --reference_label 'SmolLM3-3B-Base (64k)' \
    --title 'SmolLM3 on RULER before and after context extension' \
    --caption "$caption" --out scripts/ruler/doc/smollm3_stage3_4k_baseline
```

## 在独立目录复现基线评估

以下命令记录完整评估的参数，仅在需要重新生成预测时使用。
命令假定当前节点已分配四块图形处理器（GPU），并使用本地缓存中的模型和数据集。
[环境配置说明](../README.md)列出评估和官方评分所需的依赖。
命令创建独立的结果目录，保留原作业的逐样本文件。
原文件位于 `.orchestrator/runs/20261230_015137_smollm3-stage3-4k-baseline/evaluation/`。

```bash
export RULER_ROOT=/scratch/jhu/sma76/ext-kang/ruler_work
export EVAL_PYTHON="$RULER_ROOT/venv-eval/bin/python"
export HF_HOME=/scratch/jhu/sma76/ext-kang/cache/hf
export HF_HUB_OFFLINE=1 RULER_OFFICIAL=1 RULER_FULL=1
out=$(mktemp -d "$RULER_ROOT/stage3-4k.XXXXXXXX")
export RULER_LOG_DIR="$out/logs"
NUM_GPUS=4 bash scripts/ruler/run_eval.sh \
    --ckpt_path /scratch/jhu/sma76/ext-kang/mid_training_assets/smollm3_stage3_4720000 \
    --max_position_embeddings 65536 \
    --dataset_repo Erstin/ruler-smollm3-8k-64k-n100 \
    --dataset_revision 4014223e960ffc67a70877cc7b0ebebda133abed \
    --seq_lengths 8192 16384 32768 65536 \
    --strict_tokenizer --out_dir "$out"
```
