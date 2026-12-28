# SmolLM3-3B Long-Context CPT 方案 A 最终配置、2 节点 HSDP 提交与监控指标报告（`T = 8,000` 单 Epoch 版）

> **最终锁定配置（`1A + 3A + 4A` + `batch_multiple=32` + 高 MFU per-stage `micro_bs`）**：
> - **总步数与预算**：`T = 8,000` 步，统一 FLOPs 预算 $B_{\text{FLOP}} = 735,133,336,892,080,128,000$（$7.35133 \times 10^{20}$），**全部 8 组实验严格 $\le 29.16\text{B} < 31\text{B}$（100% 单 Epoch）**。
> - **并行拓扑**：2 节点 × 8 卡 H100 80GB HSDP（`dp_replicate=2, dp_shard=8, CP=1`，`effective_dp = 16`，Full AC）。
> - **Checkpoint 策略（4A）**：严格按各自总 FLOPs 的 **10%–100%** 保存 **10 个完整 DCP checkpoint**（`save_step_zero: false`，所有配置均已通过 `train_midtrain.py --dry-run` 校验）。

---

## 一、全部 8 套正式配置与高 MFU Per-Stage `micro_bs` 汇总

> 显存估算基于我们 20 组真实 H100 80GB FSDP4 Full-AC 实测拟合公式（全点误差 $<0.2\text{ GiB}$）：
> $\text{Alloc (HSDP8)} \approx 6.27 + 10.02 \times (\text{micro\_bs}\cdot s / 32768)\text{ GiB}$，$\text{Reserved} \approx \text{Alloc} + 9.5\text{ GiB}$。
> 所有配置优先最大化 `micro_bs` 使 `grad_accum` 压至 **1–2**（消除多余 FSDP AllGather/ReduceScatter 与跨节点同步），将每卡预留显存控制在 `~55–66 GiB`（79.18 GiB 物理显存下留出 `~13–24 GiB` 余量）。

| 配置文件（`configs/`） | LR / RoPE / 重置 | Stage 1 `(s, bs)` → **`micro_bs` (`acc`, 预留)** | Stage 2 `(s, bs)` → **`micro_bs` (`acc`, 预留)** | Stage 3 `(s, bs)` → **`micro_bs` (`acc`, 预留)** | FLOPs 利用率 | 总 Tokens |
|---|---|---|---|---|---:|---:|
| **`track1_baseline.yaml`** | 2-stage / `2e6→5e6` / 重置 | `(32768, 64)` → **`4`** (`acc=1`, ~56G) | `(65536, 32)` → **`2`** (`acc=1`, ~56G) | — | **100.00%** | 16.78B |
| **`track1_sl_only.yaml`** | 2-stage / `5e6` / 重置 | `(29440, 48)` → **`3`** (`acc=1`, ~43G) | `(57344, 48)` → **`1`** (`acc=3`, ~33G)* | `(65536, 48)` → **`1`** (`acc=3`, ~36G) | **99.71%** | 16.79B |
| **`track1_joint.yaml`** | 2-stage / `5e6` / 重置 | `(8192, 320)` → **`20`** (`acc=1`, ~66G)† | `(10240, 544)` → **`2`** (`acc=17`, ~22G)‡ | `(65536, 32)` → **`2`** (`acc=1`, ~56G) | **99.995%** | 29.16B |
| **`track1_fixed_tps.yaml`** | 2-stage / `5e6` / 重置 | `(65536, 32)` → **`2`** (`acc=1`, ~56G) | `(16384, 128)` → **`8`** (`acc=1`, ~56G) | `(65536, 32)` → **`2`** (`acc=1`, ~56G) | **99.998%** | 16.78B |
| **`track2_baseline.yaml`** | 1-stage / `5e6` / 不重置 | `(32768, 64)` → **`4`** (`acc=1`, ~56G) | `(65536, 32)` → **`2`** (`acc=1`, ~56G) | — | **100.00%** | 16.78B |
| **`track2_sl_only.yaml`** | 1-stage / `5e6` / 不重置 | `(40960, 48)` → **`3`** (`acc=1`, ~53G) | `(50176, 48)` → **`3`** (`acc=1`, ~62G) | `(65536, 48)` → **`1`** (`acc=3`, ~36G) | **99.79%** | 17.27B |
| **`track2_joint.yaml`** | 1-stage / `5e6` / 不重置 | `(8192, 480)` → **`15`** (`acc=2`, ~53G) | `(26624, 96)` → **`6`** (`acc=1`, ~65G) | `(65536, 32)` → **`2`** (`acc=1`, ~56G) | **99.96%** | 27.59B |
| **`track2_fixed_tps.yaml`** | 1-stage / `5e6` / 不重置 | `(16384, 128)` → **`8`** (`acc=1`, ~56G) | `(32768, 64)` → **`4`** (`acc=1`, ~56G) | `(65536, 32)` → **`2`** (`acc=1`, ~56G) | **100.00%** | 16.78B |

> **极少数边界 Stage 的调优备忘**：
> - `*` `track1_sl_only` Stage 2（`s=57344, pg=3`）：`micro_bs=3` 需 ~68.5G 预留（略紧），默认填 `1` 绝对安全；实跑前可在 8 卡上试 1 步确认是否可提至 `3`。
> - `†` `track1_joint` Stage 1（`s=8192, pg=20`）：默认 `micro_bs=20`（`acc=1`, ~66G）；若显存略紧，只需在 JSON 里改为 `10`（`acc=2`, ~41G）。
> - `‡` `track1_joint` Stage 2（`s=10240, pg=34=2×17`）：`micro_bs=17` 需 ~69.0G 预留（略紧），默认填 `2`；若实测 8 卡 HSDP8 能放下 `17`，改 JSON 里的 `"micro_bs": 17` 即可把 `acc` 从 17 压到 2。

### 1.1 精确 10 等分 FLOPs Checkpoint 步号（10%–100%）

| 实验 | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`track1_baseline` / `track2_baseline`** | 992 | 1,983 | 2,974 | 3,966 | 4,648 | 5,318 | 5,989 | 6,659 | 7,330 | 8,000 |
| **`track1_sl_only`** | 1,542 | 3,084 | 4,323 | 4,877 | 5,431 | 5,985 | 6,540 | 7,094 | 7,555 | 8,000 |
| **`track1_joint` (`g=32`)** | 1,237 | 2,474 | 3,710 | 4,509 | 5,065 | 5,621 | 6,177 | 6,733 | 7,330 | 8,000 |
| **`track1_fixed_tps` (U-opt)** | 671 | 1,342 | 2,627 | 3,929 | 4,648 | 5,318 | 5,989 | 6,659 | 7,330 | 8,000 |
| **`track2_sl_only`** | 943 | 1,886 | 2,828 | 3,771 | 4,713 | 5,656 | 6,531 | 7,108 | 7,554 | 8,000 |
| **`track2_joint` (`g=32, qs=256`)** | 825 | 1,649 | 2,473 | 3,297 | 4,121 | 4,945 | 5,779 | 6,660 | 7,330 | 8,000 |
| **`track2_fixed_tps`** | 1,303 | 2,386 | 3,306 | 3,977 | 4,648 | 5,318 | 5,989 | 6,659 | 7,330 | 8,000 |

---

## 二、可视化总览（已更新为 `batch_multiple=32` 最终版）

- **Track 1（两阶段 Cosine LR, `T=8,000`）**：[fig_a1_t8000_track1_schedules.png](figures/fig_a1_t8000_track1_schedules.png) / [PDF](figures/fig_a1_t8000_track1_schedules.pdf)
- **Track 2（单阶段 Cosine LR, `T=8,000`）**：[fig_a2_t8000_track2_schedules.png](figures/fig_a2_t8000_track2_schedules.png) / [PDF](figures/fig_a2_t8000_track2_schedules.pdf)
- **10 等分 Checkpoint 分布 + 全单 Epoch Token 验证**：[fig_a3_t8000_checkpoints_and_tokens.png](figures/fig_a3_t8000_checkpoints_and_tokens.png) / [PDF](figures/fig_a3_t8000_checkpoints_and_tokens.pdf)

---

## 三、2 节点 × 8 卡 H100 HSDP 提交审计与启动命令

### 3.1 审计发现并已修复的问题
原有 `cluster/train_multi.sbatch` 与 `cluster/train_node.sh` 是针对 Skipjack 4 卡节点 + CP 写的（硬编码了 `--gpus-per-node=4`、`--nproc-per-node=4`、`--cp 2 --shard 4`），**直接提交到 2 节点 × 8 卡 HSDP 会报错**。现已新建专用的 2 节点 HSDP 启动脚本并验证通过：
- **Slurm 作业脚本**：[cluster/train_multi_hsdp16.sbatch](cluster/train_multi_hsdp16.sbatch)（`--nodes=2 --ntasks-per-node=1 --gpus-per-node=8 --cpus-per-task=64 --mem=480G --time=3-00:00:00`）
- **单节点拉起脚本**：[cluster/train_node_hsdp.sh](cluster/train_node_hsdp.sh)（使用 `torch.distributed.run --nnodes=$SLURM_NNODES --node-rank=$SLURM_NODEID --nproc-per-node=$GPUS_PER_NODE --rdzv-backend=c10d --rdzv-endpoint=$MASTER_ADDR:$MASTER_PORT`，直接读取 YAML 里的 `dp_replicate: 2, dp_shard: 8, context_parallel_degree: 1` 及 per-stage `micro_bs`）

### 3.2 2 节点 HSDP 底层核查结论
| 模块 | 2 节点 × 8 卡（`world_size=16`）检查结果 |
|---|---|
| 设备绑定与通信初始化 | `setup()` 使用 `LOCAL_RANK`（0..7）绑定本机 GPU，`dist.init_process_group("nccl")` 使用全局 `RANK`（0..15）与 `WORLD_SIZE=16`，支持跨节点 NCCL |
| 2D HSDP Mesh | `parallelize()` 调用 `init_device_mesh("cuda", (2, 8))` + `fully_shard(..., mesh=mesh)`：节点内 8 卡走 NVLink FSDP2，节点间仅做梯度 AllReduce |
| 数据切分与验证集 | `loader(root, rank, dp=16)` 为 16 张卡分配互不重叠的 `dp_rank=0..15`；`MidTrainValidator` 的 `aligned_batches(..., dp_world_size=16)` 自动对齐并按 rank 顺序确定性汇总 |
| DCP Checkpoint 保存与恢复 | `MidTrainCheckpointManager` 通过共享存储（WekaFS/Lustre）做同步 `dcp.save/load`，支持 10 个等比例 FLOPs checkpoint 保存与断点恢复 |

### 3.3 正式提交命令示例（在 2×8 卡 H100 集群根目录执行）
```bash
# 1. 先本地 dry-run 核对 10 个 checkpoint 与 world=16
$PYTHON scripts/Mid-training/train_midtrain.py --dry-run \
  --config scripts/Mid-training/configs/track2_fixed_tps.yaml

# 2. 提交 2 节点 × 8 卡 H100 HSDP 正式训练（按目标集群替换 account / partition / bundle）
sbatch --account=<ACCT> --partition=<PART> \
  scripts/Mid-training/cluster/train_multi_hsdp16.sbatch \
  scripts/Mid-training/configs/track2_fixed_tps.yaml \
  /shared/runs/t2_fixed_tps \
  --bundle /shared/prolong_full_bundle

# 3. 如需从某个 checkpoint 断点续训
sbatch --account=<ACCT> --partition=<PART> \
  scripts/Mid-training/cluster/train_multi_hsdp16.sbatch \
  scripts/Mid-training/configs/track2_fixed_tps.yaml \
  /shared/runs/t2_fixed_tps \
  --bundle /shared/prolong_full_bundle \
  --resume /shared/runs/t2_fixed_tps/checkpoints/step-4648
```

---

## 四、训练与验证记录的全部指标清单（本地 `metrics.jsonl` + 在线 W&B）

每次优化器更新（step $t = 1 \dots 8000$）都会由 rank 0 写入 `<output>/metrics.jsonl` 并实时同步到 W&B（`entity: dynamic_seq_length`, `project: smollm3-long-context-cpt`）：

### 4.1 每步训练指标（每 1 step 记录）
| 指标名 | 含义 | 精度 / 单位 |
|---|---|---|
| `step` | 1-based 优化器更新步号（1..8,000） | `int` |
| `loss` | 本步全局有效 token 的平均交叉熵损失（忽略 `-100` 边界） | `float64` |
| `valid_labels` | 本步全局参与 loss 计算的有效预测 token 数 | `int` |
| `grad_norm` | 梯度裁剪前的全局 L2 梯度范数（clip=1.0） | `float` |
| `lr` | 当前步实际生效的学习率（`peak_lr * f[u]`） | `float` |
| `length` / `batch` | 当前步的序列长度 $s_t$ 与全局批量 $n_t$ | `int` |
| `micro_bs` / `grad_accum` | 当前 stage 实际使用的单卡 `micro_bs` 与梯度累积次数 | `int` |
| `stage_index` / `rope_theta` | 当前 stage 编号（0/1）与生效的 RoPE 基底频率 | `int` / `float` |
| `n_tokens_seen` | 累计名义训练 token 数（$\sum n_i s_i$） | 本地精确 `int`（W&B float64） |
| `n_flops_seen` | 累计 `eq38` 因果模型 FLOPs（$\sum n_i(c_1 s_i + c_2 s_i^2)$） | 本地精确 `int`（W&B float64） |
| `flops_progress_pct` | 占本 run `effective_budget` 的 FLOPs 完成百分比（0–100%） | `float` |
| `step_seconds` | 本步端到端耗时（含同步，不含验证/保存） | 秒 |
| `tokens_per_second` | 16 卡全局吞吐（`batch * length / step_seconds`） | tok/s |
| `tflops_per_gpu` / `mfu` | 单卡有效算力（基于 `eq38` 因果 FLOPs）与相对峰值（H100 989 TFLOPS / A100 312 TFLOPS）的 MFU | TFLOPS / 比例 |
| `max_memory_allocated_gib` / `max_memory_reserved_gib` | 本步单卡峰值已分配 / PyTorch 预留显存 | GiB |

### 4.2 定期验证指标（默认每 `validation_interval: 400` 步及最终 step 8,000 记录）
> **64k Fixed Validation 核实**：`prepare_prolong_data.py` 已硬编码 `sequence_length = 65536`（64k）构建冻结验证集（已生成的 `bundle/validation/manifest.json` 中 `"sequence_length": 65536`），`MidTrainValidator` 读取该长度计算 `loss_fixed`（64k）和 `loss_aligned`（当前训练 $s_t$）。使用 `--full` 生成 16 卡正式全量数据集时，`--windows` 现默认设为 **`32`**（`32 × 64k ≈ 2.1M` tokens，恰好为 16 卡整倍数，零 padding 浪费）。

| W&B 指标名（同时写入 `metrics.jsonl`） | 含义 |
|---|---|
| `validation_metrics/loss_fixed`（别名 `validation_metrics/loss`） | 在**冻结 64k 验证窗口**（`s = 65,536`）上的平均 NLL（跨 schedule 主对比指标） |
| `validation_metrics/loss_aligned` | 在**相同冻结验证 target** 上按当前训练长度 $s_t$ 重切窗口后的平均 NLL |
| `validation_metrics/seq_len_fixed` / `validation_metrics/seq_len_aligned` | 固定验证长度（`65536`）与对齐验证长度（当前 $s_t$） |
| `validation_metrics/evaluated_tokens` | 两次评估校验严格相等的有效 target token 总数 |

### 4.3 Checkpoint 附带元数据（每个 `checkpoints/step-<t>/progress_milestone.json`）
记录精确 `percent`（10..100）、`midtrain_state`（含 `step`, `stage_index`, `rope_theta`, `n_tokens_seen`, `n_flops_seen`）、`dataloader` 游标、`lr_scheduler` 状态、`optimizer_initialized` 标志与配置 SHA-256 签名。
