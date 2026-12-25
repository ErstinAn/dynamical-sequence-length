# qwen3_a1b-flops-jointly_minmax_staged_5-warmup5_linear95_lr

Use the [experiment launch prompt](flops_moe_experiment_launch_prompt.md) with this specification after the target server passes smoke.

This specification trains a **Qwen3-style MoE model with about 1B active parameters** (`QWEN3-A1B`) with the **joint minimax 5-stage schedule of global batch size and sequence length, `jointly_minmax_staged_5`**, computed under a FLOPs budget, with the `warmup5_linear95_lr` learning-rate schedule, at each learning rate in the grid below. **Both the sequence length and the global batch size change between stages; the batch size is not monotone.** **This is a FLOPs-budget experiment: training progress, the budget, the checkpoint targets, and the validation targets are all counted in FLOPs, not tokens** (section "FLOPs progress mode"). It is compared with the fixed-batch runs `minmax_staged_5` and `fixed_16384` of the same LR schedule ([`qwen3_a1b-flops-minmax_staged_5-warmup5_linear95_lr-constant-bs`](../../fixed_bs_sl_schedule/optimal_sl_schedule_moe_val_aligned/minmax_staged_5-warmup5_linear95_lr-constant-bs.md), [`qwen3_a1b-flops-fixed_16384-warmup5_linear95_lr-constant-bs`](../../fixed_bs_sl_schedule/optimal_sl_schedule_moe_val_aligned/fixed_16384-warmup5_linear95_lr-constant-bs.md)), which use the same W&B project, the same LR grid, and the same FLOPs budget.

## FLOPs progress mode (required)

**Every run of this specification must run in FLOPs mode with the two FLOP coefficients given below. Never launch a formal run in tokens mode or without `c1` and `c2`.** The only tokens-mode training in this specification is the short reproduction check of the token-budget reference run (section "Reproduction check"), which is not logged to any formal project.

The repository counts training progress with a cumulative measure that is either nominal tokens or nominal FLOPs (the same design as `token_progress.py`: `progress_mode` is `tokens` or `flops`; tokens mode is the special case `c1 = 1`, `c2 = 0`). One optimizer update with global batch `b` and sequence length `s` adds

```text
tokens: b * s
flops:  b * (c1 * s + c2 * s**2)
```

**In this specification `b` changes between stages, so each update must add the FLOPs of its own global batch and length.** Check in the dry run that the progress code takes `b` from the batch schedule of each update, not from `training.global_batch_size` (which only gives the batch of update 0).

Set these fields (use the config path that the repository's progress code reads; the names below follow `token_progress.py`):

```yaml
progress_mode: flops
flops_c1: 2071871360
flops_c2: 151424
flops_budget: 54199170894764965888
```

- `flops_c1` and `flops_c2` are integers; write them exactly as above. They are the per-sequence forward+backward FLOPs `C(s) = c1 * s + c2 * s**2` of this model (paper eq. (64): causal attention, FlashAttention with score recomputation in the backward pass, no activation checkpointing, matrix products only; the output projection is counted, the input embedding lookup is not; for the MoE model only the two routed experts and the router are counted). They are not the W&B `tflops`/MFU numbers; do not replace them with those.
- `flops_budget` is the exact FLOPs of this run's complete schedule, so the plan ends at update `T = 19200` (the progress code requires `training.steps` to end at the first complete update that reaches the budget). Do not round it.
- The budget, the 10%-checkpoint targets (if any), and the 50 validation intervals are all in this FLOPs measure. Log the cumulative FLOPs (`actual_flops`, or the metric the progress code provides) to W&B next to `n_tokens_seen`, and keep the token count as a secondary record. Also log the global batch size of every update.
- In the dry run, check that the printed plan shows `progress_mode = flops`, `flops_c1`, `flops_c2`, `flops_budget`, and `steps` exactly as in this specification, and that its checkpoint and validation updates match the tables below. If the repository has no FLOPs mode, or it cannot take these values, stop and report it; do not emulate it with a token budget.

### The FLOPs budget

The common reference is the FLOPs of training at constant length 4096 with batch 256: `F = T * 256 * C(4096) = 19200 * 256 * 11,026,858,246,144 = 54,199,213,651,446,988,800` FLOPs. The joint schedule and the two fixed-batch schedules it is compared with all use at most `F`, as close to it as integer schedules allow:

| Schedule | Updates `T` | `flops_budget` (exact FLOPs of the run) | Fraction of `F` | Nominal tokens |
|---|---:|---:|---:|---:|
| `jointly_minmax_staged_5` (this specification) | 19200 | 54,199,170,894,764,965,888 | 99.9999% | 21,043,326,976 |
| `minmax_staged_5` (fixed batch 256) | 19200 | 54,189,045,532,942,401,536 | 99.9812% | 19,044,171,776 |
| `fixed_16384` (fixed batch 256) | 2838 | 54,193,983,640,779,620,352 | 99.9904% | 11,903,434,752 |

The joint schedule leaves a remainder below `F` because stage batches are multiples of 64 and stage lengths are multiples of 32. Do not add updates or change lengths or batches to close it. Compare the schedules at equal FLOPs: validation `index = i` is at `i/50` of each run's budget, and the budgets differ by less than 0.1%.

## Reference config

Use the complete configuration of this finished W&B run (a token-budget run of the earlier experiment) as the reference config:

```yaml
reference_run:
  entity: dynamic_seq_length
  project: QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned
  run_name: staged_5-warmup_lineardecay_lr-cons_bs-lr_4e-3
  run_id: f5e20e1f65794e5cb77f47f6062b7ca7
  url: https://wandb.ai/dynamic_seq_length/QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned/runs/f5e20e1f65794e5cb77f47f6062b7ca7
```

Read it with `wandb.Api().run("dynamic_seq_length/QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned/f5e20e1f65794e5cb77f47f6062b7ca7").config`. The project has more than one run with some names; always use this run ID. It ran `T = 19200` updates with a constant global batch of 256 in **tokens mode** (token budget 20,132,659,200), with `seq_len_scheduler.kind = increasing` (boundaries `[539, 11658, 16063, 17904]`, lengths `[1792, 2688, 3648, 5696, 16384]`), `warmup_steps = 960`, `decay_ratio = 0.95`, `min_lr_factor = 0`, `validator.length_mode = both`, and activation checkpointing off. Take the model, initialization, dataset, tokenizer, validation data and settings, optimizer (AdamW, betas, weight decay, gradient clipping), precision, seed, data order, checkpoint settings, process layout, and runtime settings from it. Change only these settings:

- **progress mode: tokens → flops, with `flops_c1`, `flops_c2`, `flops_budget` (section "FLOPs progress mode"); the token budget is no longer the stopping rule;**
- **the global batch size: a 5-stage schedule (`batch_size_scheduler`, section "Global batch size") instead of the constant 256, with `training.global_batch_size` set to the batch of update 0;**
- the stage boundaries and stage lengths (`seq_len_scheduler.boundaries`, `seq_len_scheduler.lengths`; section "Sequence length"), keeping `seq_len_scheduler.kind = increasing`;
- the micro-batch size of each stage and `training.local_batch_size` (section "Micro-batch size and throughput");
- the learning rate (grid below);
- validation targets in FLOPs (`validator.token_intervals = 50` intervals of the FLOPs measure) and removal of `validator.freq`;
- checkpoint targets in FLOPs (10% increments of `flops_budget`);
- W&B project, run name, and output folder.

Keep `T = 19200` optimizer updates, `training.seq_len = 16384`, the LR schedule shape and its counts (the LR follows the update index; it is **not** rescaled with the batch size), and `validator.length_mode = both`. Before generating configs, list every field you changed relative to the reference run.

**The W&B reference run is the authority** for the model, initialization, dataset, tokenizer, validation data, optimizer, and precision. If the smoke config on the target server, the launch prompt, or any local default gives a different value, use the W&B value and report the difference. Take only the environment, job file, Slurm settings, shared storage path, and W&B credentials from the smoke record. The W&B config is a resolved record (it contains object representations such as `<function ...>` and sharding reprs); map each field to the repository's YAML format instead of copying it verbatim.

Use `qwen3_a1b-flops-jointly_minmax_staged_5-warmup5_linear95_lr` as the experiment group name in config filenames and output paths.

## Model

**Take the model from the W&B reference run** (`model_spec.name = qwen3`, `model_spec.flavor = moe-1B-seqlen`, all `model_spec.model` fields, including the experts, router, load-balancing loss and its coefficient, RoPE settings with `max_seq_len = 16384`, and the initializer). Do not change any model field. A model config file in the launch request is optional; if one is given, compare it with the reference model and report differences, but do not use it to change the model.

Record the total and active parameter counts of the built model and report them with the dataset confirmation. If the repository cannot build the model from the reference config, report the gap; obtain permission before changing shared code.

## Dataset

**Use exactly the same training and validation data as the W&B reference run. This is the most important requirement of this specification.** Check every dataset field below against the W&B reference run config, not against the smoke config, a local file, an older config, or memory. Do not substitute another dataset, a re-tokenized copy, a different split, or a different training packing mode. The reference run uses:

| Item | Reference value (`config` field) |
|---|---|
| Training dataset | `dataloader.dataset = fineweb_edu_long`, `packing = stream` |
| Training data path | `dataloader.dataset_path = /checkpoint/optim/zhiqibu/data/seqlen_assets/data/fineweb_edu_240909_30b_v1` |
| Training manifest SHA-256 | `dataloader.expected_manifest_sha256 = 2ca374652bc4c4f0c8649d58672f30d17cac83a32d915d3d99c4c1e3a0a47da3` |
| Tokenizer | `hf_assets_path = /checkpoint/optim/zhiqibu/data/seqlen_assets/hf/llama3-tokenizer` |
| Validation data | `validator.artifact_path = /checkpoint/optim/zhiqibu/data/seqlen_assets/data/fineweb_edu_240909_val_v1/validation_packed_16384` |
| Validation manifest SHA-256 | `validator.expected_manifest_sha256 = 8652035304766d8edc00943b899d04a90ac0fb85d2322f807d4d24141950e831` |
| Validation settings | `validator.token_budget = 15320140` (tokens evaluated per validation; unchanged in FLOPs mode), `validator.token_intervals = 50`, `validator.eval_local_batch_size = 1`, `validator.eval_seq_len = 16384`, `validator.length_mode = both` |

`validator.dataloader.dataset` shows `c4_validation`, but the validation data come from `validator.artifact_path`. Verify which one the code actually reads.

**Confirm the dataset and the model with the user before the micro-batch tests and before any formal run.** Show the user the resolved training path, validation path, both manifest hashes (expected from W&B and computed on the server), the tokenizer path, and the first few token IDs of one training batch, and the model record from section "Model". Do not start any run until the user explicitly confirms. If a path is missing on this server, a hash differs, or any field is unclear or cannot be matched to the W&B config, stop and ask the user. Do not use a fallback dataset, and do not restore or rebuild the public dataset (`Erstin/fineweb-edu-long-30b`) unless the user asks for it.

## Model initialization and model checkpoints

| Item | Value |
|---|---|
| Initialization | Random initialization, `checkpoint.initial_load_path = null`, no pretrained or seed checkpoint (`create_seed_checkpoint = false`) |
| Seed and determinism | `debug.seed = 42`, `debug.deterministic = true` (from the reference run) |
| Checkpoint saving | `checkpoint.enable = true`, as in the reference run; schedule: 10 FLOPs-based checkpoints (below) |

**Save 10 complete checkpoints at 10% increments of `flops_budget`** (every 5,419,917,089,476,496,588 FLOPs, rounded up), including the final state, and keep all ten. Save each one after the first complete optimizer update whose cumulative FLOPs reach the target. Each checkpoint contains the model (including router and expert weights), optimizer state, data position, random-number state, completed update count, cumulative FLOPs, and token count. The completed update count at each checkpoint is the same at every learning rate:

| Schedule ID | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `jointly_minmax_staged_5` | 2249 | 4498 | 6747 | 8982 | 10974 | 12967 | 14839 | 16589 | 18065 | 19200 |

If an MoE kernel does not support `debug.deterministic = true`, stop and ask the user; do not turn determinism off on your own. Record the actual update, FLOPs, and token count of every checkpoint in the run report.

## Default hardware

Use the same allocation for smoke and each formal run. Change it only at the user's request.

```yaml
num_nodes: 1
gpus_per_node: 8
num_gpus: 8
gpu_type: H200
```

## Submission settings

| Field | Value | Use |
|---|---|---|
| `max_concurrent_runs` | `null` | Optional limit across this batch. Omitted or null means no user limit. |
| `wandb_entity` | **dynamic_seq_length** | Confirmed W&B entity for the formal runs. |
| `wandb_project` | **FLOPS_QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned** | The FLOPs-budget project of this model, shared with the fixed-batch FLOPs runs. It differs from the reference run's project. |
| `wandb_run_name` | **jointly_minmax_staged_5-warmup_lineardecay_lr-lr_{x}** | Replace `{x}` with the LR as written in `lr_grid`. The prefix `jointly_` marks the joint batch + length schedule. |

The project `FLOPS_QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned` also holds (or will hold) the fixed-batch runs `minmax_staged_5-...` and `fixed_16384-...`; it may not exist yet if no FLOPs run has started, and the first run creates it. Check before submitting that it does not yet contain a run with the same name as one of this specification's runs; if it does, stop and ask the user; do not overwrite, resume, or rename it on your own. Do not log any run of this specification to the token-budget project `QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned`.

## Run settings

Every run uses `T = 19200` optimizer updates. **The global batch size follows the 5-stage schedule in section "Sequence length and global batch size"** (from 64 to 960 sequences per update). The run ends after update `T`, which is the first complete update whose cumulative FLOPs reach `flops_budget = 54,199,170,894,764,965,888` (exactly equal). Record the nominal tokens (21,043,326,976, W&B `n_tokens_seen`) and the valid-token count (`n_valid_tokens_seen`) separately; do not add updates. `T` does not count gradient accumulation steps.

## Learning rate

Use 5% linear warmup to the **peak learning rate**, then linear decay to zero, computed from `T = 19200`: `warmup_steps = 960`, `decay_ratio = 0.95` (TorchTitan decays over 18240 updates), `min_lr_factor = 0`.

The LR depends only on the update index, as in the fixed-batch runs. Do not scale it with the global batch size.

```yaml
lr_grid: [2e-3, 4e-3]
```

Run `jointly_minmax_staged_5` at every learning rate in `lr_grid`. Use **seed 42** for every run. This gives **2 runs** in this specification. Set `optimizer.learning_rate` to the grid value. Do not add or remove learning rates. The fixed-batch specifications of this LR schedule use the same grid.

| Schedule ID | LR | W&B run name |
|---|---|---|
| `jointly_minmax_staged_5` | 2e-3 | `jointly_minmax_staged_5-warmup_lineardecay_lr-lr_2e-3` |
| `jointly_minmax_staged_5` | 4e-3 | `jointly_minmax_staged_5-warmup_lineardecay_lr-lr_4e-3` |

If a run diverges (training loss rising for several hundred updates, gradient norm growing by an order of magnitude, or non-finite loss), stop it and report it; do not restart it with another LR on your own.

## Sequence length and global batch size

The schedule was computed with the joint minimax method under the FLOPs budget `F` (`scheduler_compute/minimax_schedule.py --mode joint --c1 2071871360 --c2 151424 --T 19200 --warmup 960 --decay-ratio 0.95 --H 16384 --s-lo 1024 --ref-len 4096 --ref-batch 256 --n-min 64 --batch-multiple 64 --K 5 --qs 32`). Length and batch change at the same stage boundaries; batches are multiples of 64 and at least 64. The table below is the script output.

Use a zero-based update index `u`. Stage `k` uses its length and its global batch for every update `start_update <= u < end_update`, for all gradient accumulation steps of the update. Stop at `u == T`.

| Stage | `start_update` | `end_update` | Updates | Sequence length | Global batch | FLOPs | Nominal tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 8872 | 8872 | 1120 | 960 | 21,381,737,375,072,256,000 | 9,539,174,400 |
| 2 | 8872 | 13974 | 5102 | 2208 | 512 | 13,878,547,423,149,686,784 | 5,767,790,592 |
| 3 | 13974 | 16647 | 2673 | 4416 | 256 | 8,281,466,757,187,633,152 | 3,021,815,808 |
| 4 | 16647 | 17956 | 1309 | 8416 | 128 | 4,718,614,225,795,678,208 | 1,410,117,632 |
| 5 | 17956 | 19200 | 1244 | 16384 | 64 | 5,938,805,113,559,711,744 | 1,304,428,544 |
| Total | 0 | 19200 | 19200 | | | 54,199,170,894,764,965,888 | 21,043,326,976 |

### Sequence length

In the config: `seq_len_scheduler.kind = increasing`, `seq_len_scheduler.boundaries = [8872, 13974, 16647, 17956]`, `seq_len_scheduler.lengths = [1120, 2208, 4416, 8416, 16384]`, encoded in the same way as the reference run (its values are `[539, 11658, 16063, 17904]` and `[1792, 2688, 3648, 5696, 16384]`). The other `seq_len_scheduler` fields of the reference run (`length = 1024`, `min_length = 512`, `max_length = 1536`, `period_steps`, ...) belong to other scheduler kinds and do not bound the lengths of `kind = increasing`; keep them as in the reference run and check in the dry run that every update uses the length of its stage.

### Global batch size

The trainer (`DynamicSeqBSTrainer`) takes the global batch of each update from `batch_size_scheduler`, independently of the sequence-length schedule. Before writing the config, read `batch_size_scheduler`, `_set_batch_step`, and `dataloader.set_batch_shape` in the repository, and verify batch, length and accumulation on both sides of each boundary as described in the formal run guide. The trainer enforces these constraints (a violation is an error):

1. every update's global batch is divisible by `dp * microbatch` (gradient accumulation `A = global_batch // (dp * microbatch)` is recomputed every update);
2. `training.global_batch_size` equals the batch of the first update, and `training.local_batch_size` equals the micro-batch of the first update;
3. for `kind = increasing`, `batch_sizes` are strictly increasing and `boundaries` strictly increasing and within the training steps. A boundary `b` means that step `b` still belongs to the old stage and the new value starts at step `b + 1` (steps counted from 1), so the zero-based `start_update` of a stage is its boundary.

**This batch schedule is not monotone, so `kind = increasing` cannot express it. Use `batch_size_scheduler.kind = piecewise_linear` with `anchor_steps`, with an anchor pair at every stage boundary so that the value jumps between two adjacent steps and is never interpolated, in the same way as the reference run encodes its `microbatch_scheduler`.** This use of `piecewise_linear` for the global batch has not been verified in the repository. The intended values are:

```yaml
# global batch per zero-based update u (stage table above)
u in [0, 8872): 960
u in [8872, 13974): 512
u in [13974, 16647): 256
u in [16647, 17956): 128
u in [17956, 19200): 64
training.global_batch_size: 960   # batch of update 0
```

Before any micro-batch test, build the three schedules (`seq_len_scheduler`, `batch_size_scheduler`, `microbatch_scheduler`) with their `build()` functions and print the value of every update. Check all 19200 updates against the stage table and the micro-batch table below, in particular the last update of each stage and the first update of the next. Also check that the gradient accumulation count is an integer at every update. Show the user the values around every boundary. If any update differs, stop and report it; obtain permission before changing shared code.

## Micro-batch size and throughput

Keep the reference parallelism, as in every run of the reference project: `D = 8` data-parallel replicas (`parallelism.data_parallel_replicate_degree = 8`, `data_parallel_shard_degree = 1`), no FSDP, no activation checkpointing, and no tensor, pipeline, context, or expert parallelism. Keep `D * m * A = b` at every update, where `b` is the stage's global batch, `m` the sequences per micro-batch on each GPU, and `A` the gradient accumulation steps per optimizer update. `m` and `A` are constant within a stage and change at stage boundaries.

The micro-batch sizes follow the rule of the fixed-batch specifications, adapted to a variable batch. The finished runs of the reference project used up to 6656 × 16 = 106,496 tokens per GPU without running out of memory, and throughput grows with the tokens per micro-batch. Each stage uses the largest integer `m` such that `m * s` stays within that amount **and `m` divides `b / 8`**, so that `A = b / (8 m)` is an integer. **`m` need not be a power of 2** (the trainer only requires that `dp * m` divides the global batch): batches are multiples of 64, and many of them, divided by 8, have few factors of 2 (for example 832 / 8 = 104 = 8 * 13), so a power of 2 would force a small `m` and slow those stages. The reference run used `m = [32, 32, 16, 16, 4]` for its stages `[1792, 2688, 3648, 5696, 16384]` with batch 256.

| Stage | Sequence length | Global batch `b` | `m` | `A` | Tokens per GPU micro-batch | Fallback `m` (power of 2) | Fallback `A` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1120 | 960 | 60 | 2 | 67,200 | 8 | 15 |
| 2 | 2208 | 512 | 32 | 2 | 70,656 | 32 | 2 |
| 3 | 4416 | 256 | 16 | 2 | 70,656 | 16 | 2 |
| 4 | 8416 | 128 | 8 | 2 | 67,328 | 8 | 2 |
| 5 | 16384 | 64 | 4 | 2 | 65,536 | 4 | 2 |

`training.local_batch_size = 60` (the micro-batch of update 0).

1. Use these values directly; do not run a micro-batch search. Peak reserved memory above 90% of the GPU is acceptable, as in the finished runs. The number of sequences per micro-batch is limited only by the token limit above. Some stages use more than 32 sequences per micro-batch, more than the reference runs did. Stages with an `m` that is not a power of 2 have not been used in the reference runs. Check every stage as below; if an `m` fails (out of memory, an error, or clearly lower tokens per second than the fallback), use the fallback `m` and `A` of the table and report it.
2. Check each stage once with a few complete optimizer updates at its length, micro-batch, and accumulation, including optimizer-state allocation and one validation pass in `length_mode = both`. Record peak memory and input tokens per second. Only if a stage runs out of memory, use its fallback `m` and `A` from the table (halve again, keeping `m` a divisor of `b / 8`, only if the fallback also runs out of memory) and report it. The micro-batch does not change the FLOPs count.
3. Use the same `m` per stage at both learning rates. Write the per-stage `m` into the config with the reference run's `microbatch_scheduler` encoding (`kind = piecewise_linear`, one anchor pair at each stage boundary, as in the reference run), and check in the dry run that every update uses the `m` of its stage.
4. **Normalize gradients for the global batch of the current update** (the stage's `b`), not for 256 and not for the batch of update 0. Do not apply the accumulation divisor twice. Check it at one update of a stage with large `A` and one with small `A`. Include the load-balancing loss as the reference model defines it, and scale it across accumulation steps in the same way as the cross-entropy. Do not change the global batch size, the parallelism, or the schedule to fit memory; if a length does not fit at `m = 1`, report it.

Keep every other runtime setting as in the reference run, including `dataloader.num_workers`, `pin_memory`, `prefetch_factor`, `compile.enable = false`, `optimizer.implementation`, and `metrics.log_freq`. Record the peak memory and tokens per second of each stage, the validation time at each length, and the estimated wall-clock time of each run, and report them to the user before starting formal runs.

## Restart

Save the completed update count, cumulative FLOPs, token count, model state, optimizer state, data position, and random-number state in each checkpoint. On restart, use the completed update count as the next index `u`, to restore the LR, the cumulative FLOPs, and the stage length, global batch, and micro-batch. Check that the restored cumulative FLOPs equal the plan's value at that update and that the first update after restart uses the global batch of its stage. Do not advance `u` after a skipped optimizer update. Record retries and their extra FLOPs and tokens separately.

## Run checks

Before training, check for every run:

- The config has `progress_mode = flops`, `flops_c1 = 2071871360`, `flops_c2 = 151424`, `flops_budget = 54199170894764965888`, and the dry-run plan ends at `steps = 19200`.
- The stages are contiguous, start at zero, and end at `T = 19200`, with the boundaries, lengths, and global batches of section "Sequence length and global batch size". Every length is a multiple of 32, at least 1024, and at most 16384, and lengths do not decrease. Every global batch is a multiple of 64 and at least 64.
- At every update, `8 * m * A` equals the global batch of its stage.
- The FLOPs total equals `flops_budget` and does not exceed `F`:

```text
C(s) = 2071871360 * s + 151424 * s**2
8872 * 960 * C(1120) + 5102 * 512 * C(2208) + 2673 * 256 * C(4416) + 1309 * 128 * C(8416) + 1244 * 64 * C(16384) == 54199170894764965888  <=  F = 54199213651446988800
```

- The LR follows section "Learning rate" (for a decay schedule: first update, peak, first decrease, final update), independent of the batch.
- The 51 validation updates and the 10 checkpoint updates match the tables in this specification.

Check the update, global batch, FLOPs, and token counts during training and after restart.

## Evaluation and output

Use the same validation data, per-validation token budget, and metrics as the reference run (section "Dataset"). Use `validator.token_intervals = 50` and remove `validator.freq`: **in FLOPs mode the 50 intervals divide `flops_budget`**, so the targets are `ceil(i * flops_budget / 50)` FLOPs for `i = 0, ..., 50`. Evaluate 51 times: once before training (`i = 0`), at 49 intermediate FLOPs targets, and once after the final update. Evaluate after the first complete update that reaches each target and record the actual update, FLOPs, and token count. Do not change `T` or the boundaries to align evaluation points. Because the batch changes, the validation updates are not evenly spaced in updates. They are:

```text
0, 450, 900, 1350, 1800, 2249, 2699, 3149, 3599, 4049, 4498, 4948, 5398, 5848, 6297, 6747, 7197, 7647, 8097, 8546, 8982, 9381, 9779, 10177, 10576, 10974, 11373, 11771, 12170, 12568, 12967, 13365, 13764, 14139, 14489, 14839, 15189, 15539, 15889, 16239, 16589, 16898, 17198, 17499, 17800, 18065, 18292, 18519, 18746, 18973, 19200
```

Keep `validator.length_mode = both`, as in the reference run: every validation evaluates the training-aligned length and the fixed length 16384, and logs `validation_metrics/loss_aligned` and `validation_metrics/loss_fixed`. The aligned length is the training length of the last completed update; the validation before training uses the length of update 0 (1120). Check the rule at the first validation after each stage change. The validation batch does not depend on the training batch: keep `validator.token_budget = 15320140` tokens per validation and `validator.eval_local_batch_size = 1` at every length. The packed validation sequences are 16384 long; check how the code cuts them at each aligned length of this schedule (1120, 2208, 4416, 8416, 16384), and record the length, `num_sequences`, `num_sequences_aligned`, and `evaluated_tokens` of every validation.

Before any micro-batch test or formal run, show the user the validation plan (FLOPs targets, updates, and lengths), with the config fields and code path that set them.

Report the validation loss as the language-model cross-entropy only, without the load-balancing loss. Log the training cross-entropy and the load-balancing loss separately. Also log the expert load statistics and the dropped-token fraction that the model code provides.

Compare `jointly_minmax_staged_5` with the fixed-batch `minmax_staged_5` and `fixed_16384` runs at the same LR by `validation_metrics/loss_fixed` (16384) at the same validation index, that is, at the same fraction of the FLOPs budget; the final validation is the main comparison. Losses at different aligned lengths are not directly comparable.

### Reproduction check

Before the first formal run, check that the setup on this server reproduces the reference run: generate the reference `staged_5` config (tokens mode, constant batch 256, as it ran) at its own LR, train it for the first 384 updates (the first intermediate validation target is reached within them), do not log this check to any formal project, and compare validations `index = 0` and `index = 1` (`loss_aligned`, `loss_fixed`, `num_sequences`, `num_sequences_aligned`, `evaluated_tokens`) and the training loss of each update with [`f5e20e1f`](https://wandb.ai/dynamic_seq_length/QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned/runs/f5e20e1f65794e5cb77f47f6062b7ca7). Show the comparison to the user. The losses must agree up to numerical noise; if anything differs, stop and report it before the formal runs. If the same server already passed this check for a fixed-batch FLOPs specification of the same reference run, show that record instead of repeating it. Then run the dry run of this specification in FLOPs mode and show its plan (FLOPs, lengths, global batches, micro-batches) next to the tables above.

Produce one configuration for each learning rate under `qwen3_a1b-flops-jointly_minmax_staged_5-warmup5_linear95_lr`, with the selected micro-batch values, and a launcher for the 2 runs. Record each run's input settings (including `progress_mode`, `flops_c1`, `flops_c2`, `flops_budget`, and the batch schedule), batch configuration, update count, FLOPs, token count, validation results (with length), and training time.

Prepare the configurations and hardware tests first. Start full training only when the user requests it.
