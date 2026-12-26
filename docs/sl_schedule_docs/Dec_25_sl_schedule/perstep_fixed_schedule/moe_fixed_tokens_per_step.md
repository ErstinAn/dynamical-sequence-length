# QWEN3-A1B (MoE) with fixed tokens per update

[Launch instructions](flops_fixed_tokens_experiment_launch_prompt.md) · [Schedules and overrides](fixed_token_schedules.json) · [Plot](fixed_tokens_per_step.png) · [PDF](fixed_tokens_per_step.pdf)

Prepare **three runs**, one per LR curve. For each run, copy its own completed minimax configuration from `dynamic_seq_length/FLOPS_QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned`. Preserve the peak LR and the LR at every update. The new schedule sets the sequence length `s` and derives the global batch `b = 1048576 / s`. This changes how many sequences each update contains. Every update processes **1,048,576 nominal tokens**.

Use `baseline` as the only W&B tag for each new run. Set `WANDB_TAGS=baseline` for every formal launch and restart.

## Matched references

All three reference runs carry both W&B tags `baseline` and `minmax_schedule`. Each finished 19,200 updates and logged validation indices 0–50. The recorded training revision is `8cc815b78c1548e231052448a9bd5239bec7a75e`.

| LR curve | Peak LR | Warmup steps | `decay_ratio` | `min_lr_factor` | Completed W&B reference |
|---|---:|---:|---:|---:|---|
| Constant | 1e-3 | 0 | null | 1 | [`0775e6e7c6a140a1958d70a5447f01c0`](https://wandb.ai/dynamic_seq_length/FLOPS_QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned/runs/0775e6e7c6a140a1958d70a5447f01c0) |
| Warmup + linear decay | 4e-3 | 960 | 0.95 | 0 | [`31a5916faec14b6ab0c41849505cd1ba`](https://wandb.ai/dynamic_seq_length/FLOPS_QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned/runs/31a5916faec14b6ab0c41849505cd1ba) |
| Warmup + stable + decay | 4e-3 | 960 | 0.2 | 0 | [`1819f27ff023451ab1758ed68cf1c5fb`](https://wandb.ai/dynamic_seq_length/FLOPS_QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned/runs/1819f27ff023451ab1758ed68cf1c5fb) |

Keep `lr_scheduler.decay_type = linear` and `lr_scheduler.total_steps = null`. The warmup and linear decay run uses 5% warmup and 95% decay. WSD uses 5% warmup, 75% stable LR and 20% decay. Use the reference's update indexing, including the TorchTitan transition at the end of the plateau. Never scale the LR with the batch.

## Compute budget and batch sizes

Keep `training.steps = 19200` and `training.seq_len = 16384`. Each new run processes **20,132,659,200 nominal tokens** and uses the full model-specific FLOPs limit. With `c1 = 2071871360` and `c2 = 151424`, each update adds `b × s × (c1 + c2 × s)` FLOPs. The step-weighted mean length is exactly 4,096, so the new `flops_budget` equals `19200 × 1048576 × (c1 + c2 × 4096) = 54199213651446988800`.

The original minimax runs used 256 sequences per update. Their integer stages left a small remainder under the same limit. The table gives the exact totals from their recorded lengths and boundaries. Keep the new integer budget in the YAML even when the W&B interface rounds large values.

| Reference curve | Reference FLOPs | Reference tokens | New FLOPs |
|---|---:|---:|---:|
| Constant | 54,159,604,569,234,997,248 | 17,969,332,224 | 54,199,213,651,446,988,800 |
| Warmup + linear decay | 54,189,045,532,942,401,536 | 19,044,171,776 | 54,199,213,651,446,988,800 |
| Warmup + stable + decay | 54,199,114,460,943,089,664 | 18,856,378,368 | 54,199,213,651,446,988,800 |

## Schedule overrides

Each YAML block contains only schedule-dependent fields. Merge its dotted keys into the matching reference's `fixed` mapping. Keep `seq_len_scheduler.kind = increasing` and `microbatch_scheduler.kind = piecewise_linear`. The global batch schedule also uses `piecewise_linear`. Its anchors override the inactive constant `batch_size` field. Preserve the remaining reference fields and use a fresh run ID and output directory.

The stage tables use **one-based inclusive optimizer steps**. The JSON uses zero-based intervals `[start, end)`. At boundary `b`, step `b` uses the earlier stage and step `b + 1` starts the next stage. Adjacent anchors make both batch schedules jump at the same step as the length. The exact discrete solver allows up to five stages. All three curves use five. For constant LR, step 940 uses length 1,024 and batch 1,024. Step 941 uses length 2,048 and batch 512.

For eight replicas, choose the largest divisor `m` of `global_batch / 8` with `m × s ≤ 106,496`, following the reference microbatch rule for a variable global batch. This gives **2 accumulation steps** at every update. Confirm memory on the training server before submission.

### Constant · peak LR 1e-3

- Reference run `minmax_staged_5-cons_lr-cons_bs-lr_1e-3`
- New run `fixed_tokens_per_step-cons_lr-lr_1e-3`

| Stage | First step | Last step | Length | Global batch | Microbatch per GPU | Accumulation |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 940 | 1024 | 1024 | 64 | 2 |
| 2 | 941 | 12404 | 2048 | 512 | 32 | 2 |
| 3 | 12405 | 16479 | 4096 | 256 | 16 | 2 |
| 4 | 16480 | 17342 | 8192 | 128 | 8 | 2 |
| 5 | 17343 | 19200 | 16384 | 64 | 4 | 2 |

```yaml
fixed:
  flops_budget: 54199213651446988800
  seq_len_scheduler.boundaries: [940, 12404, 16479, 17342]
  seq_len_scheduler.lengths: [1024, 2048, 4096, 8192, 16384]
  training.global_batch_size: 1024
  batch_size_scheduler.kind: piecewise_linear
  batch_size_scheduler.anchor_steps: [1, 940, 941, 12404, 12405, 16479, 16480, 17342, 17343]
  batch_size_scheduler.batch_sizes: [1024, 1024, 512, 512, 256, 256, 128, 128, 64]
  training.local_batch_size: 64
  microbatch_scheduler.anchor_steps: [1, 940, 941, 12404, 12405, 16479, 16480, 17342, 17343]
  microbatch_scheduler.batch_sizes: [64, 64, 32, 32, 16, 16, 8, 8, 4]
```

Checkpoint steps at 10% increments of FLOPs

```text
2232, 4402, 6572, 8742, 10912, 13004, 14924, 16775, 18065, 19200
```

Validation steps for indices 0–50, in order

```text
0, 465, 929, 1364, 1798, 2232, 2666, 3100, 3534, 3968
4402, 4836, 5270, 5704, 6138, 6572, 7006, 7440, 7874, 8308
8742, 9176, 9610, 10044, 10478, 10912, 11346, 11780, 12214, 12620
13004, 13388, 13772, 14156, 14540, 14924, 15308, 15692, 16076, 16460
16775, 17087, 17384, 17611, 17838, 18065, 18292, 18519, 18746, 18973, 19200
```

### Warmup + linear decay · peak LR 4e-3

- Reference run `minmax_staged_5-warmup_lineardecay_lr-cons_bs-lr_4e-3`
- New run `fixed_tokens_per_step-warmup_lineardecay_lr-lr_4e-3`

| Stage | First step | Last step | Length | Global batch | Microbatch per GPU | Accumulation |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 958 | 1024 | 1024 | 64 | 2 |
| 2 | 959 | 12401 | 2048 | 512 | 32 | 2 |
| 3 | 12402 | 16478 | 4096 | 256 | 16 | 2 |
| 4 | 16479 | 17341 | 8192 | 128 | 8 | 2 |
| 5 | 17342 | 19200 | 16384 | 64 | 4 | 2 |

```yaml
fixed:
  flops_budget: 54199213651446988800
  seq_len_scheduler.boundaries: [958, 12401, 16478, 17341]
  seq_len_scheduler.lengths: [1024, 2048, 4096, 8192, 16384]
  training.global_batch_size: 1024
  batch_size_scheduler.kind: piecewise_linear
  batch_size_scheduler.anchor_steps: [1, 958, 959, 12401, 12402, 16478, 16479, 17341, 17342]
  batch_size_scheduler.batch_sizes: [1024, 1024, 512, 512, 256, 256, 128, 128, 64]
  training.local_batch_size: 64
  microbatch_scheduler.anchor_steps: [1, 958, 959, 12401, 12402, 16478, 16479, 17341, 17342]
  microbatch_scheduler.batch_sizes: [64, 64, 32, 32, 16, 16, 8, 8, 4]
```

Checkpoint steps at 10% increments of FLOPs

```text
2233, 4403, 6573, 8743, 10913, 13004, 14924, 16776, 18065, 19200
```

Validation steps for indices 0–50, in order

```text
0, 465, 929, 1365, 1799, 2233, 2667, 3101, 3535, 3969
4403, 4837, 5271, 5705, 6139, 6573, 7007, 7441, 7875, 8309
8743, 9177, 9611, 10045, 10479, 10913, 11347, 11781, 12215, 12620
13004, 13388, 13772, 14156, 14540, 14924, 15308, 15692, 16076, 16460
16776, 17088, 17384, 17611, 17838, 18065, 18292, 18519, 18746, 18973, 19200
```

### Warmup + stable + decay · peak LR 4e-3

- Reference run `minmax_staged_5-wsd_lr-cons_bs-lr_4e-3`
- New run `fixed_tokens_per_step-wsd_lr-lr_4e-3`

| Stage | First step | Last step | Length | Global batch | Microbatch per GPU | Accumulation |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 5928 | 1024 | 1024 | 64 | 2 |
| 2 | 5929 | 13054 | 2048 | 512 | 32 | 2 |
| 3 | 13055 | 15815 | 4096 | 256 | 16 | 2 |
| 4 | 15816 | 16888 | 8192 | 128 | 8 | 2 |
| 5 | 16889 | 19200 | 16384 | 64 | 4 | 2 |

```yaml
fixed:
  flops_budget: 54199213651446988800
  seq_len_scheduler.boundaries: [5928, 13054, 15815, 16888]
  seq_len_scheduler.lengths: [1024, 2048, 4096, 8192, 16384]
  training.global_batch_size: 1024
  batch_size_scheduler.kind: piecewise_linear
  batch_size_scheduler.anchor_steps: [1, 5928, 5929, 13054, 13055, 15815, 15816, 16888, 16889]
  batch_size_scheduler.batch_sizes: [1024, 1024, 512, 512, 256, 256, 128, 128, 64]
  training.local_batch_size: 64
  microbatch_scheduler.anchor_steps: [1, 5928, 5929, 13054, 13055, 15815, 15816, 16888, 16889]
  microbatch_scheduler.batch_sizes: [64, 64, 32, 32, 16, 16, 8, 8, 4]
```

Checkpoint steps at 10% increments of FLOPs

```text
2322, 4643, 6896, 9066, 11236, 13366, 15286, 16930, 18065, 19200
```

Validation steps for indices 0–50, in order

```text
0, 465, 929, 1393, 1857, 2322, 2786, 3250, 3714, 4178
4643, 5107, 5571, 6028, 6462, 6896, 7330, 7764, 8198, 8632
9066, 9500, 9934, 10368, 10802, 11236, 11670, 12104, 12538, 12972
13366, 13750, 14134, 14518, 14902, 15286, 15670, 16009, 16321, 16633
16930, 17157, 17384, 17611, 17838, 18065, 18292, 18519, 18746, 18973, 19200
```

## Settings inherited from each matched run

Use `qwen3 / moe-1B-seqlen` with 13 layers, hidden size 1,664, 13 query heads and 1 KV head. Each layer uses 16 experts with intermediate size 416 and top-2 softmax routing. Keep `route_norm = true`, `load_balance_coeff = 0.001` and the reference loss implementation. The vocabulary has 128,256 entries and the maximum RoPE sequence length is 16,384. Inherit all remaining model and initialization settings from the reference run.

| Setting | Reference value |
|---|---|
| Progress | `progress_mode = flops`, `flops_c1 = 2071871360`, `flops_c2 = 151424`, training `token_budget = 0`, `smoke_test = false` |
| Optimizer | AdamW, `foreach`, betas (0.9, 0.95), epsilon 1e-8, weight decay 0.1, `training.max_norm = 1` |
| Initialization | Random, `debug.seed = 42`, `debug.deterministic = true`, `checkpoint.initial_load_path = null`, `create_seed_checkpoint = false` |
| Precision and runtime | `dtype = float32`, bfloat16 mixed precision parameters, float32 reductions, `loss.num_chunks = 32`, activation checkpointing and compilation disabled |
| Parallelism | 1 node with 8 H200 GPUs, 8 data parallel replicas, shard, tensor, pipeline, context and expert parallel degrees all 1 |
| Training data | `fineweb_edu_long`, `split = train`, `packing = stream`, `infinite = false`, original data order |
| Training path | `/checkpoint/optim/zhiqibu/data/seqlen_assets/data/fineweb_edu_240909_30b_v1` |
| Training manifest SHA-256 | `2ca374652bc4c4f0c8649d58672f30d17cac83a32d915d3d99c4c1e3a0a47da3` |
| Tokenizer | `/checkpoint/optim/zhiqibu/data/seqlen_assets/hf/llama3-tokenizer` |
| Validation artifact | `/checkpoint/optim/zhiqibu/data/seqlen_assets/data/fineweb_edu_240909_val_v1/validation_packed_16384` |
| Validation manifest SHA-256 | `8652035304766d8edc00943b899d04a90ac0fb85d2322f807d4d24141950e831` |
| Validation | `validator.length_mode = both`, `eval_seq_len = 16384`, `eval_local_batch_size = 1`, `validator.token_budget = 15320140`, `validator.token_intervals = 50` |
| Checkpoints | `checkpoint.enable = true`, `async_mode = disabled`, `keep_latest_k = 0`, `last_save_model_only = false`. Retain all ten complete checkpoints. |
| Logging | Online W&B with the original metrics, `metrics.log_freq = 1`, `metrics.x_axis = n_flops_seen` |

The FLOPs plan triggers validation and checkpointing at the first completed update that reaches each threshold. Keep the validation budget separate from the training token budget. For aligned validation at index 0 use the first training length. For later indices use the length of the most recently completed update.

## Reproduce the schedules

Run these commands from the repository root with NumPy installed. The `--discrete-only` option uses branch and bound to minimize the truncation objective over integer boundaries. The truncation weights are nondecreasing for all three LR curves, so an optimal schedule can use increasing lengths. The solver permits unused lengths and searches without an initial continuous curve. The supplied YAML and JSON already contain the results. The training server only needs the resolved schedules. Both models share the same length and global batch schedule for a given LR shape because the same-model FLOPs constraint reduces to a mean length of at most 4,096 and the solver cancels the peak LR scale. Each model uses its own FLOPs coefficients and microbatch sizes.

```bash
solver=scripts/schedule_compute/fixed_token_schedule.py
args=(--discrete-only --T 19200 --s-lo 1024 --H 16384 --qs 32 --K 5
      --ref-len 4096 --ref-batch 256 --tokens-per-step 1048576
      --batch-multiple 64 --c1 2071871360 --c2 151424)
python "$solver" "${args[@]}" --const-lr --out moe_constant.json
python "$solver" "${args[@]}" --warmup 960 --decay-ratio 0.95 --min-lr-factor 0 --out moe_linear.json
python "$solver" "${args[@]}" --warmup 960 --decay-ratio 0.2 --min-lr-factor 0 --out moe_wsd.json
```
