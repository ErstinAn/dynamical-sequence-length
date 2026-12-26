# 序列长度调度工具

本目录提供两个独立的调度脚本，按训练约束区分使用：

- [minimax_schedule.py](minimax_schedule.py)：一般情形下的极小极大（Minimax）调度，同时权衡梯度噪声项与上下文截断项。
  - `--mode fixed`：固定批量大小，只优化序列长度。用 `--batch` 指定批量大小，默认等于 `--ref-batch`。
  - `--mode joint`：同时优化序列长度和批量大小。要求 `c2 > 0`。用 `--n-min` 和 `--batch-multiple` 指定批量下限和步长。
- [fixed_token_schedule.py](fixed_token_schedule.py)：固定每步词元数（$n_t s_t = C$）时的简化调度。此时梯度噪声项为常数，直接最小化原始上下文截断项。参见 [Llama3-1B 实验配置](../../docs/sl_schedule_docs/Dec_25_sl_schedule/perstep_fixed_schedule/dense_fixed_tokens_per_step.md)。
  - 当 $c_2 > 0$ 且采用同模型参考长度预算时，最优调度等价于步平均长度约束 $\bar s \le s_{\mathrm{ref}}$，与模型成本系数 $c_1, c_2$ 及其比值 $c_2/c_1$ 无关，可直接省略 `--c1` 和 `--c2`。
  - 当 $c_2 = 0$（纯词元预算）时，只要预算可行，全程取最大长度 $H$（批量 $C/H$）即为唯一最优解。

## 主要参数

| 输入 | 参数 |
|---|---|
| 成本系数 | 按 [FLOPs 说明](flops_budget_eq38.md) 计算 `--c1` 和 `--c2`。`minimax_schedule.py` 必填（纯词元预算用 `fixed` 和 `--c1 1 --c2 0`）；`fixed_token_schedule.py` 在参考预算且 $c_2 > 0$ 时可省略，指定 `--budget-flops` 或 `--c2 0` 时需提供。 |
| 训练步数和长度范围 | `--T` 是参数更新次数。`--s-lo` 和 `--H` 是最短和最长序列长度，默认均须是 `--qs`（默认 32）的倍数。 |
| 学习率曲线 | 三选一。恒定学习率用 `--const-lr`，线性衰减用 `--decay-ratio`（可加 `--warmup`），自定义曲线用 `--lr-file` 读取含 T 个数值的 JSON 数组。 |
| 预算与批量约束 | 默认预算等于按 `--ref-len`（默认 4096）和 `--ref-batch`（默认 256）训练 T 步的成本，也可用 `--budget-flops` 直接指定总预算。`fixed_token_schedule.py` 另支持 `--tokens-per-step` 显式指定 $C$（默认等于 `ref-len * ref-batch`），以及 `--n-min`、`--batch-multiple`（设为 `0` 时保留实数批量 $C/L$）。 |

## 如何运行

在本目录安装依赖，然后按需运行对应脚本。以下均以 Llama3-1B（19,200 步，最多 5 个阶段）为例。

```bash
python3 -m pip install numpy scipy
```

### 1. 固定批量或联合优化（`minimax_schedule.py`）

```bash
python3 minimax_schedule.py --mode fixed --c1 7414710272 --c2 229376 \
  --T 19200 --warmup 960 --decay-ratio 0.95 --s-lo 1024 --H 16384 \
  --batch 256 --K 5 --out schedule.json
```

### 2. 固定每步词元数 $n_t s_t = C$（`fixed_token_schedule.py`）

只需要可执行分段时，使用 `--discrete-only`。脚本直接调用 `exact_fixed_token_stages(bb, L_cand, H, B_s, K)`，其中 `B_s` 是所有更新的序列长度之和的上限，`K` 是最多允许的阶段数。此模式跳过连续解，JSON 中的连续解诊断为 `null`。

当截断权重 $bb_t$ 单调不减时，把较长的序列分给较晚的更新不会增加目标函数。求解器针对每组可选长度，用分支定界搜索有序整数边界。每个节点暂时放松边界的顺序和整数约束，按每节省一单位长度的目标函数增量计算下界。相邻边界可以重合，空阶段会被省略。若候选长度有 $m$ 种且 $K<m$，需要检查最多 $\binom{m}{K}$ 组长度，密集网格可能较慢。

不加 `--discrete-only` 时仍会计算连续参考曲线。对于单调不减的权重和不超过 128 组的长度组合，默认采用精确离散求解。其他一般情形保留原来的局部搜索。输出的 `stage_solver` 标识实际使用的方法。自定义 LR 导致截断权重不单调时，精确模式会明确报错。单阶段或全程可取最大可行长度时可以直接求解。

```bash
# 参考长度预算（c2 > 0，与 c1/c2 无关，可省略 --c1 和 --c2）
python3 fixed_token_schedule.py --discrete-only \
  --T 19200 --warmup 960 --decay-ratio 0.95 --s-lo 1024 --H 16384 \
  --ref-len 4096 --ref-batch 256 --batch-multiple 64 --K 5 --out schedule.json

# 若需核对具体 FLOPs 或使用绝对预算，可附加 --c1、--c2（及 --budget-flops）
python3 fixed_token_schedule.py --discrete-only --c1 7414710272 --c2 229376 \
  --T 19200 --warmup 960 --decay-ratio 0.95 --s-lo 1024 --H 16384 \
  --ref-len 4096 --ref-batch 256 --batch-multiple 64 --K 5 --out schedule.json
```

读取 `schedule.json` 中的 `stages`。每段从第 `start` 步开始，到第 `end` 步之前结束（步号从 0 开始）。`seq_len` 和 `batch` 分别表示该阶段的序列长度和全局批量大小。

在本目录运行 `python3 -m unittest -v test_fixed_token_schedule` 可检查小规模穷举、阶段上限、整数 FLOPs 预算和三条实验 LR 曲线的切换点。

## 给 agent 的提示词

> 请读取我的模型和训练配置。若训练固定批量大小或同时调整批量和序列长度，按 `flops_budget_eq38.md` 计算 `c1` 和 `c2`，用 `minimax_schedule.py` 的 `[fixed 或 joint]` 模式生成 `schedule.json`；若训练固定每步词元数（`n_t * s_t = C`），直接用 `fixed_token_schedule.py` 生成 `schedule.json`（采用同模型参考预算且 `c2 > 0` 时无需计算 `c1/c2`）。列出每段的起止步、序列长度和全局批量大小，并核对总成本与每步词元数是否满足预算与对齐约束。
