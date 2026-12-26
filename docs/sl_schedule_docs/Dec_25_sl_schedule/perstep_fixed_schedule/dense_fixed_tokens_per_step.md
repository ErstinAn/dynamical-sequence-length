# Llama3-1B (Dense) with fixed tokens per update

[Launch instructions](flops_fixed_tokens_experiment_launch_prompt.md) · [Schedules and overrides](fixed_token_schedules.json) · [Plot](fixed_tokens_per_step.png) · [PDF](fixed_tokens_per_step.pdf)

Prepare **three runs**, one per LR curve. For each run, copy its own completed minimax configuration from `dynamic_seq_length/FLOPS_Llama3-1B-20B_Fineweb-edu_val-sl-aligned`. Preserve the peak LR and the LR at every update. The new schedule sets the sequence length `s` and derives the global batch `b = 1048576 / s`. This changes how many sequences each update contains. Every update processes **1,048,576 nominal tokens**.

Use `baseline` as the only W&B tag for each new run. Set `WANDB_TAGS=baseline` for every formal launch and restart.

## Matched references

All three reference runs carry both W&B tags `baseline` and `minmax_schedule`. Each finished 19,200 updates and logged validation indices 0–50. The recorded training revision is `8cc815b78c1548e231052448a9bd5239bec7a75e`.

| LR curve | Peak LR | Warmup steps | `decay_ratio` | `min_lr_factor` | Completed W&B reference |
|---|---:|---:|---:|---:|---|
| Constant | 5e-4 | 0 | null | 1 | [`357b2bdaf7cd4f32bfd0cbc1df896d99`](https://wandb.ai/dynamic_seq_length/FLOPS_Llama3-1B-20B_Fineweb-edu_val-sl-aligned/runs/357b2bdaf7cd4f32bfd0cbc1df896d99) |
| Warmup + linear decay | 2e-3 | 960 | 0.95 | 0 | [`66dd16cfeee445708ee9fce358db48fa`](https://wandb.ai/dynamic_seq_length/FLOPS_Llama3-1B-20B_Fineweb-edu_val-sl-aligned/runs/66dd16cfeee445708ee9fce358db48fa) |
| Warmup + stable + decay | 2e-3 | 960 | 0.2 | 0 | [`a2edb65d7e3a49d98217092ae91b50ad`](https://wandb.ai/dynamic_seq_length/FLOPS_Llama3-1B-20B_Fineweb-edu_val-sl-aligned/runs/a2edb65d7e3a49d98217092ae91b50ad) |

Keep `lr_scheduler.decay_type = linear` and `lr_scheduler.total_steps = null`. The warmup and linear decay run uses 5% warmup and 95% decay. WSD uses 5% warmup, 75% stable LR and 20% decay. Use the reference's update indexing, including the TorchTitan transition at the end of the plateau. Never scale the LR with the batch.

## Compute budget and batch sizes

Keep `training.steps = 19200` and `training.seq_len = 16384`. Each new run processes **20,132,659,200 nominal tokens** and uses the full model-specific FLOPs limit. With `c1 = 7414710272` and `c2 = 229376`, each update adds `b × s × (c1 + c2 × s)` FLOPs. The step-weighted mean length is exactly 4,096, so the new `flops_budget` equals `19200 × 1048576 × (c1 + c2 × 4096) = 168192953407871385600`.

The original minimax runs used 256 sequences per update. Their integer stages left a small remainder under the same limit. The table gives the exact totals from their recorded lengths and boundaries. Keep the new integer budget in the YAML even when the W&B interface rounds large values.

| Reference curve | Reference FLOPs | Reference tokens | New FLOPs |
|---|---:|---:|---:|
| Constant | 168,159,259,683,639,525,376 | 18,782,552,064 | 168,192,953,407,871,385,600 |
| Warmup + linear decay | 168,185,652,157,815,455,744 | 19,521,961,984 | 168,192,953,407,871,385,600 |
| Warmup + stable + decay | 168,190,209,361,855,905,792 | 19,402,063,872 | 168,192,953,407,871,385,600 |

## Schedule overrides

Each YAML block contains only schedule-dependent fields. Merge its dotted keys into the matching reference's `fixed` mapping. Keep `seq_len_scheduler.kind = increasing` and `microbatch_scheduler.kind = piecewise_linear`. The global batch schedule also uses `piecewise_linear`. Its anchors override the inactive constant `batch_size` field. Preserve the remaining reference fields and use a fresh run ID and output directory.

The stage tables use **one-based inclusive optimizer steps**. The JSON uses zero-based intervals `[start, end)`. At boundary `b`, step `b` uses the earlier stage and step `b + 1` starts the next stage. Adjacent anchors make both batch schedules jump at the same step as the length. The exact discrete solver allows up to five stages. All three curves use five. For constant LR, step 940 uses length 1,024 and batch 1,024. Step 941 uses length 2,048 and batch 512.

For eight replicas, choose the largest divisor `m` of `global_batch / 8` with `m × s ≤ 53,248`, following the reference microbatch rule for a variable global batch. This gives **4 accumulation steps** at every update. Confirm memory on the training server before submission.

### Constant · peak LR 5e-4

- Reference run `minmax_staged_5-cons_lr-cons_bs-lr_5e-4`
- New run `fixed_tokens_per_step-cons_lr-lr_5e-4`

| Stage | First step | Last step | Length | Global batch | Microbatch per GPU | Accumulation |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 940 | 1024 | 1024 | 32 | 4 |
| 2 | 941 | 12404 | 2048 | 512 | 16 | 4 |
| 3 | 12405 | 16479 | 4096 | 256 | 8 | 4 |
| 4 | 16480 | 17342 | 8192 | 128 | 4 | 4 |
| 5 | 17343 | 19200 | 16384 | 64 | 2 | 4 |

```yaml
fixed:
  flops_budget: 168192953407871385600
  seq_len_scheduler.boundaries: [940, 12404, 16479, 17342]
  seq_len_scheduler.lengths: [1024, 2048, 4096, 8192, 16384]
  training.global_batch_size: 1024
  batch_size_scheduler.kind: piecewise_linear
  batch_size_scheduler.anchor_steps: [1, 940, 941, 12404, 12405, 16479, 16480, 17342, 17343]
  batch_size_scheduler.batch_sizes: [1024, 1024, 512, 512, 256, 256, 128, 128, 64]
  training.local_batch_size: 32
  microbatch_scheduler.anchor_steps: [1, 940, 941, 12404, 12405, 16479, 16480, 17342, 17343]
  microbatch_scheduler.batch_sizes: [32, 32, 16, 16, 8, 8, 4, 4, 2]
```

Checkpoint steps at 10% increments of FLOPs

```text
2063, 4097, 6132, 8166, 10200, 12235, 14164, 16084, 17765, 19200
```

Validation steps for indices 0–50, in order

```text
0, 420, 839, 1249, 1656, 2063, 2470, 2877, 3284, 3690
4097, 4504, 4911, 5318, 5725, 6132, 6539, 6945, 7352, 7759
8166, 8573, 8980, 9387, 9794, 10200, 10607, 11014, 11421, 11828
12235, 12628, 13012, 13396, 13780, 14164, 14548, 14932, 15316, 15700
16084, 16468, 16815, 17160, 17478, 17765, 18052, 18339, 18626, 18913, 19200
```

### Warmup + linear decay · peak LR 2e-3

- Reference run `minmax_staged_5-warmup_lineardecay_lr-cons_bs-lr_2e-3`
- New run `fixed_tokens_per_step-warmup_lineardecay_lr-lr_2e-3`

| Stage | First step | Last step | Length | Global batch | Microbatch per GPU | Accumulation |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 958 | 1024 | 1024 | 32 | 4 |
| 2 | 959 | 12401 | 2048 | 512 | 16 | 4 |
| 3 | 12402 | 16478 | 4096 | 256 | 8 | 4 |
| 4 | 16479 | 17341 | 8192 | 128 | 4 | 4 |
| 5 | 17342 | 19200 | 16384 | 64 | 2 | 4 |

```yaml
fixed:
  flops_budget: 168192953407871385600
  seq_len_scheduler.boundaries: [958, 12401, 16478, 17341]
  seq_len_scheduler.lengths: [1024, 2048, 4096, 8192, 16384]
  training.global_batch_size: 1024
  batch_size_scheduler.kind: piecewise_linear
  batch_size_scheduler.anchor_steps: [1, 958, 959, 12401, 12402, 16478, 16479, 17341, 17342]
  batch_size_scheduler.batch_sizes: [1024, 1024, 512, 512, 256, 256, 128, 128, 64]
  training.local_batch_size: 32
  microbatch_scheduler.anchor_steps: [1, 958, 959, 12401, 12402, 16478, 16479, 17341, 17342]
  microbatch_scheduler.batch_sizes: [32, 32, 16, 16, 8, 8, 4, 4, 2]
```

Checkpoint steps at 10% increments of FLOPs

```text
2063, 4098, 6132, 8167, 10201, 12235, 14165, 16085, 17765, 19200
```

Validation steps for indices 0–50, in order

```text
0, 420, 839, 1250, 1657, 2063, 2470, 2877, 3284, 3691
4098, 4505, 4912, 5318, 5725, 6132, 6539, 6946, 7353, 7760
8167, 8573, 8980, 9387, 9794, 10201, 10608, 11015, 11422, 11829
12235, 12629, 13013, 13397, 13781, 14165, 14549, 14933, 15317, 15701
16085, 16469, 16815, 17160, 17478, 17765, 18052, 18339, 18626, 18913, 19200
```

### Warmup + stable + decay · peak LR 2e-3

- Reference run `minmax_staged_5-wsd_lr-cons_bs-lr_2e-3`
- New run `fixed_tokens_per_step-wsd_lr-lr_2e-3`

| Stage | First step | Last step | Length | Global batch | Microbatch per GPU | Accumulation |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 5928 | 1024 | 1024 | 32 | 4 |
| 2 | 5929 | 13054 | 2048 | 512 | 16 | 4 |
| 3 | 13055 | 15815 | 4096 | 256 | 8 | 4 |
| 4 | 15816 | 16888 | 8192 | 128 | 4 | 4 |
| 5 | 16889 | 19200 | 16384 | 64 | 2 | 4 |

```yaml
fixed:
  flops_budget: 168192953407871385600
  seq_len_scheduler.boundaries: [5928, 13054, 15815, 16888]
  seq_len_scheduler.lengths: [1024, 2048, 4096, 8192, 16384]
  training.global_batch_size: 1024
  batch_size_scheduler.kind: piecewise_linear
  batch_size_scheduler.anchor_steps: [1, 5928, 5929, 13054, 13055, 15815, 15816, 16888, 16889]
  batch_size_scheduler.batch_sizes: [1024, 1024, 512, 512, 256, 256, 128, 128, 64]
  training.local_batch_size: 32
  microbatch_scheduler.anchor_steps: [1, 5928, 5929, 13054, 13055, 15815, 15816, 16888, 16889]
  microbatch_scheduler.batch_sizes: [32, 32, 16, 16, 8, 8, 4, 4, 2]
```

Checkpoint steps at 10% increments of FLOPs

```text
2097, 4194, 6280, 8315, 10349, 12383, 14341, 16216, 17765, 19200
```

Validation steps for indices 0–50, in order

```text
0, 420, 839, 1259, 1678, 2097, 2517, 2936, 3355, 3775
4194, 4614, 5033, 5452, 5872, 6280, 6687, 7094, 7501, 7908
8315, 8722, 9128, 9535, 9942, 10349, 10756, 11163, 11570, 11977
12383, 12790, 13189, 13573, 13957, 14341, 14725, 15109, 15493, 15871
16216, 16561, 16903, 17191, 17478, 17765, 18052, 18339, 18626, 18913, 19200
```

## Settings inherited from each matched run

Use `llama3 / 1B` with 16 layers, hidden size 2,048, 32 query heads, 8 KV heads, SwiGLU intermediate size 8,192 and tied input and output weights. The vocabulary has 128,256 entries and the maximum RoPE sequence length is 16,384. Inherit all remaining model and initialization settings from the reference run.

| Setting | Reference value |
|---|---|
| Progress | `progress_mode = flops`, `flops_c1 = 7414710272`, `flops_c2 = 229376`, training `token_budget = 0`, `smoke_test = false` |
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
      --batch-multiple 64 --c1 7414710272 --c2 229376)
python "$solver" "${args[@]}" --const-lr --out dense_constant.json
python "$solver" "${args[@]}" --warmup 960 --decay-ratio 0.95 --min-lr-factor 0 --out dense_linear.json
python "$solver" "${args[@]}" --warmup 960 --decay-ratio 0.2 --min-lr-factor 0 --out dense_wsd.json
```
