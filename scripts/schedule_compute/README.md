# Minimax 序列长度调度

[minimax_schedule.py](minimax_schedule.py) 根据学习率曲线和训练预算，计算每个阶段的序列长度和全局批量大小（每次参数更新使用的序列数）。

- `--mode fixed` 固定批量大小，只优化序列长度。用 `--batch` 指定批量大小，默认等于 `--ref-batch`。
- `--mode joint` 同时优化序列长度和批量大小。此模式要求 `c2 > 0`。用 `--n-min` 和 `--batch-multiple` 指定批量下限和步长。

除模式外，还需提供以下输入。

| 输入 | 参数 |
|---|---|
| 成本系数 | 按 [FLOPs 说明](flops_budget_eq38.md) 计算 `--c1` 和 `--c2`。按 token 计预算时，用 `fixed` 和 `--c1 1 --c2 0`。 |
| 训练步数和长度范围 | `--T` 是参数更新次数。`--s-lo` 和 `--H` 是最短和最长序列长度，默认都须是 32 的倍数。 |
| 学习率曲线 | 三选一。恒定学习率用 `--const-lr`，线性衰减用 `--decay-ratio`（可加 `--warmup`），自定义曲线用 `--lr-file` 读取含 T 个数值的 JSON 数组。 |

默认预算等于按序列长度 4096、全局批量大小 256 训练 T 步的成本。用 `--ref-len` 和 `--ref-batch` 修改参考配置，或用 `--budget-flops` 直接指定总预算。

## 如何运行

在本目录安装依赖，然后运行脚本。下例为 Llama3-1B 计算最多 5 个阶段的调度。

```bash
python3 -m pip install numpy scipy
python3 minimax_schedule.py --mode fixed --c1 7414710272 --c2 229376 \
  --T 19200 --warmup 960 --decay-ratio 0.95 --s-lo 1024 --H 16384 \
  --batch 256 --K 5 --out schedule.json
```

读取 `schedule.json` 中的 `stages`。每段从第 `start` 步开始，到第 `end` 步之前结束。步号从 0 开始。`seq_len` 和 `batch` 分别表示序列长度和全局批量大小。

## 给 agent 的提示词

> 请读取我的模型和训练配置，按 flops_budget_eq38.md 计算 c1 和 c2。用 minimax_schedule.py 的 [fixed 或 joint] 模式生成 schedule.json。列出每段的起止步、序列长度和全局批量大小，并核对总成本是否在预算内。
