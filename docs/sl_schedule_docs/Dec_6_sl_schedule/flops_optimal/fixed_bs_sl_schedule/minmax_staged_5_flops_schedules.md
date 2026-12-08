# FLOPs 预算下的 minimax 5 段调度（固定 bs）

这里给出 FLOPs 预算、固定 batch 下的 minimax 5 段序列长度调度，Llama3-1B 和 QWEN3-A1B 各一套。

- 调度：`minmax_staged_5_flops_schedules.json`，结构是 `{llama|qwen: {const|linear|wsd: [[start, end, seq_len], ...]}}`，每个区间是 `[start, end)`。
- 图：`minmax_staged_5_flops_schedules.pdf` 和 `.png`（画图脚本 `docs/figs/flops_optimal/fig_flops.py` 的输出，也存了一份在 `docs/figs/flops_optimal/`）。
- 实验 spec：`optimal_sl_schedule_dense_val_aligned/` 和 `optimal_sl_schedule_moe_val_aligned/`，由 `scheduler_compute/spec_gen/gen_flops_specs.py` 和 `gen_flops_prompts.py` 生成。

## 1. 设定

| 项目 | 值 |
|---|---|
| 更新步数 T、batch n | 19200、256（固定） |
| 长度范围 | [1024, 16384]，目标长度 H = 16384，段长是 32 的倍数 |
| 段数 | 5 |
| LR 形状 | const：`--const-lr`；linear：`--warmup 960 --decay-ratio 0.95`；WSD：`--warmup 960 --decay-ratio 0.2` |
| 每条长度为 s 的序列的 FLOPs | C(s) = c1·s + c2·s²（论文 eq. (64)：causal + FlashAttention，不开 activation checkpointing） |
| Llama3-1B | c1 = 7,414,710,272，c2 = 229,376 |
| QWEN3-A1B | c1 = 2,071,871,360，c2 = 151,424 |
| 预算 | F = T·n·C(4096)，即全程 4096 的 run 的 FLOPs。Llama 1.6819e20，Qwen 5.4199e19 |

c1、c2 的来源和推导见 `docs/flops_budget_eq38.md`；论文怎么改见 `docs/paper_revision_flop_coefficients.md`。

复现命令（在仓库根目录运行，Qwen 把 c1、c2 换掉即可）：

```bash
python3 scheduler_compute/minimax_schedule.py --mode fixed --c1 7414710272 --c2 229376 \
  --T 19200 --H 16384 --s-lo 1024 --ref-len 4096 --ref-batch 256 --K 5 --qs 32 --const-lr
```

Llama 的三套结果与 `docs/minimax_schedule_guide.md` 第 7 节验证表的 fixed 三行完全一致。

## 2. 调度（起始步 : 长度）

| 模型 | LR | 段 1 | 段 2 | 段 3 | 段 4 | 段 5 |
|---|---|---|---|---|---|---|
| Llama3-1B | const | 0 : 1952 | 9826 : 3264 | 14819 : 5568 | 17247 : 9600 | 18371 : 16384 |
| Llama3-1B | linear | 0 : 1568 | 583 : 3424 | 16841 : 5312 | 18227 : 9312 | 18740 : 16384 |
| Llama3-1B | WSD | 0 : 2400 | 9144 : 3616 | 14201 : 5888 | 18230 : 9376 | 18809 : 16384 |
| QWEN3-A1B | const | 0 : 1984 | 10378 : 3360 | 15330 : 5728 | 17578 : 9696 | 18548 : 16384 |
| QWEN3-A1B | linear | 0 : 1792 | 591 : 3328 | 16868 : 5344 | 18274 : 9408 | 18779 : 16384 |
| QWEN3-A1B | WSD | 0 : 2400 | 9336 : 3552 | 14331 : 5632 | 18257 : 9312 | 18830 : 16384 |

## 3. 预算、token 数与离散化损失

| 模型 | LR | 用掉的 FLOPs 预算 | token 数 / 全程 4096 的 token 数 | 5 段相对连续解的分数增加 |
|---|---|---|---|---|
| Llama3-1B | const | 99.980% | 93.3% | 2.05% |
| Llama3-1B | linear | 99.996% | 97.0% | 1.38% |
| Llama3-1B | WSD | 99.998% | 96.4% | 3.24% |
| QWEN3-A1B | const | 99.927% | 89.3% | 2.28% |
| QWEN3-A1B | linear | 99.981% | 94.6% | 1.73% |
| QWEN3-A1B | WSD | 100.000% | 93.7% | 3.22% |

- **token 数少于全程 4096。** 长序列的注意力成本按 s² 增长，所以同样的 FLOPs 能处理的 token 更少。Qwen 的 c2/c1 是 Llama 的 2.4 倍，少得更多。
- **预算未用满。** 长度取 32 的倍数之后，剩下的 FLOPs 不够再把某一段加长 32。
- **两个模型的调度很接近。** Qwen 最后一段 16384 开始得略晚，const 下前几段的边界也更靠后。
- **和 token 预算版本不同。** token_optimal 下两个模型共用一套调度；这里两个模型各用一套。

## 4. 图

![FLOPs 预算下的调度](minmax_staged_5_flops_schedules.png)

图的布局：
- 第一行是 3 种 LR 形状。
- 第二、三行分别是 Llama3-1B 和 QWEN3-A1B 的序列长度：细线是连续解，粗线是 5 段调度。

画图脚本是 `docs/figs/flops_optimal/fig_flops.py`，读取 `run_json/` 里 6 个脚本输出（含连续解）。
