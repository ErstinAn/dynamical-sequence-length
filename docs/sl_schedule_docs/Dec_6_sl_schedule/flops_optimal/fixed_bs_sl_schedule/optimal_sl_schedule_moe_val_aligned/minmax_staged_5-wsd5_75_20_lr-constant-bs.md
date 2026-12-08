# qwen3_a1b-flops-minmax_staged_5-wsd5_75_20_lr-constant-bs

Use the [experiment launch prompt](flops_moe_experiment_launch_prompt.md) with this specification after the target server passes smoke.

This specification trains a **Qwen3-style MoE model with about 1B active parameters** (`QWEN3-A1B`) with the **minimax 5-stage sequence-length schedule `minmax_staged_5`**, computed for a fixed batch size under a FLOPs budget, under the `wsd5_75_20_lr-constant-bs` learning-rate schedule, at each learning rate in the grid below. **This is a FLOPs-budget experiment: training progress, the budget, the checkpoint targets, and the validation targets are all counted in FLOPs, not tokens** (section "FLOPs progress mode"). It is compared with the `fixed_16384` runs of the companion specification [`qwen3_a1b-flops-fixed_16384-wsd5_75_20_lr-constant-bs`](fixed_16384-wsd5_75_20_lr-constant-bs.md) at the same learning rates and the same FLOPs budget.

## FLOPs progress mode (required)

**Every run of this specification must run in FLOPs mode with the two FLOP coefficients given below. Never launch a formal run in tokens mode or without `c1` and `c2`.** The only tokens-mode training in this specification is the short reproduction check of the token-budget reference run (section "Reproduction check"), which is not logged to any formal project.

The repository counts training progress with a cumulative measure that is either nominal tokens or nominal FLOPs (the same design as `token_progress.py`: `progress_mode` is `tokens` or `flops`; tokens mode is the special case `c1 = 1`, `c2 = 0`). One optimizer update with global batch `b` and sequence length `s` adds

```text
tokens: b * s
flops:  b * (c1 * s + c2 * s**2)
```

Set these fields (use the config path that the repository's progress code reads; the names below follow `token_progress.py`):

```yaml
progress_mode: flops
flops_c1: 2071871360
flops_c2: 151424
flops_budget: 54199114460943089664
```

- `flops_c1` and `flops_c2` are integers; write them exactly as above. They are the per-sequence forward+backward FLOPs `C(s) = c1 * s + c2 * s**2` of this model (paper eq. (64): causal attention, FlashAttention with score recomputation in the backward pass, no activation checkpointing, matrix products only; the output projection is counted, the input embedding lookup is not; for the MoE model only the two routed experts and the router are counted). They are not the W&B `tflops`/MFU numbers; do not replace them with those.
- `flops_budget` is the exact FLOPs of this run's complete schedule, so the plan ends at update `T = 19200` (the progress code requires `training.steps` to end at the first complete update that reaches the budget). Do not round it.
- The budget, the 10%-checkpoint targets (if any), and the 50 validation intervals are all in this FLOPs measure. Log the cumulative FLOPs (`actual_flops`, or the metric the progress code provides) to W&B next to `n_tokens_seen`, and keep the token count as a secondary record.
- In the dry run, check that the printed plan shows `progress_mode = flops`, `flops_c1`, `flops_c2`, `flops_budget`, and `steps` exactly as in this specification, and that its checkpoint and validation updates match the tables below. If the repository has no FLOPs mode, or it cannot take these values, stop and report it; do not emulate it with a token budget.

### The FLOPs budget

The common reference is the FLOPs of training at constant length 4096: `F = T * 256 * C(4096) = 19200 * 256 * 11,026,858,246,144 = 54,199,213,651,446,988,800` FLOPs. Every run of the minimax and the fixed_16384 specifications for this model uses at most `F`, as close to it as integer schedules allow:

| Schedule | Updates `T` | `flops_budget` (this run's exact FLOPs) | Fraction of `F` | Nominal tokens |
|---|---:|---:|---:|---:|
| `minmax_staged_5` (this specification) | 19200 | 54,199,114,460,943,089,664 | 99.9998% | 18,856,378,368 |
| `fixed_16384` | 2838 | 54,193,983,640,779,620,352 | 99.9904% | 11,903,434,752 |

The minimax schedule leaves a remainder below `F` because stage lengths are multiples of 32: the remainder is smaller than the cost of lengthening any stage by 32. Do not add updates or change lengths to close it.

Compare the two schedules at equal FLOPs: validation `index = i` is at `i/50` of each run's budget, and the budgets differ by less than 0.1%.

## Reference config

Use the complete configuration of this finished W&B run (a token-budget run of the earlier experiment) as the reference config:

```yaml
reference_run:
  entity: dynamic_seq_length
  project: QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned
  run_name: staged_5-wsd_lr-cons_bs-lr_4e-3
  run_id: 958583d1dc934182b43a778297f545ca
  url: https://wandb.ai/dynamic_seq_length/QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned/runs/958583d1dc934182b43a778297f545ca
```

Read it with `wandb.Api().run("dynamic_seq_length/QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned/958583d1dc934182b43a778297f545ca").config`. The project has more than one run with some names; always use this run ID. It ran `T = 19200` updates with global batch 256 in **tokens mode** (token budget 20,132,659,200), with `seq_len_scheduler.kind = increasing` (boundaries `[638, 9290, 14316, 17887]`, lengths `[1056, 2112, 3232, 6144, 16384]`), `warmup_steps = 960`, `decay_ratio = 0.2`, `min_lr_factor = 0`, `validator.length_mode = both`, and activation checkpointing off. Take the model, initialization, dataset, tokenizer, validation data and settings, optimizer (AdamW, betas, weight decay, gradient clipping), precision, seed, data order, checkpoint settings, process layout, and runtime settings from it. Change only these settings:

- **progress mode: tokens → flops, with `flops_c1`, `flops_c2`, `flops_budget` (section "FLOPs progress mode"); the token budget is no longer the stopping rule;**
- the stage boundaries and stage lengths (`seq_len_scheduler.boundaries`, `seq_len_scheduler.lengths`; section "Sequence length"), keeping `seq_len_scheduler.kind = increasing`;
- the micro-batch size of each stage (section "Micro-batch size and throughput");
- the learning rate (grid below);
- validation targets in FLOPs (`validator.token_intervals = 50` intervals of the FLOPs measure) and removal of `validator.freq`;
- checkpoint targets in FLOPs (10% increments of `flops_budget`);
- W&B project (new), run name, and output folder.

Keep the global batch of 256 sequences, `training.seq_len = 16384`, the LR schedule shape, and `validator.length_mode = both`. Before generating configs, list every field you changed relative to the reference run.

**The W&B reference run is the authority** for the model, initialization, dataset, tokenizer, validation data, optimizer, and precision. If the smoke config on the target server, the launch prompt, or any local default gives a different value, use the W&B value and report the difference. Take only the environment, job file, Slurm settings, shared storage path, and W&B credentials from the smoke record. The W&B config is a resolved record (it contains object representations such as `<function ...>` and sharding reprs); map each field to the repository's YAML format instead of copying it verbatim.

Use `qwen3_a1b-flops-minmax_staged_5-wsd5_75_20_lr-constant-bs` as the experiment group name in config filenames and output paths.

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

**Save 10 complete checkpoints at 10% increments of `flops_budget`** (every 5,419,911,446,094,308,966 FLOPs, rounded up), including the final state, and keep all ten. Save each one after the first complete optimizer update whose cumulative FLOPs reach the target. Each checkpoint contains the model (including router and expert weights), optimizer state, data position, random-number state, completed update count, cumulative FLOPs, and token count. The completed update count at each checkpoint is the same at every learning rate:

| Schedule ID | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `minmax_staged_5` | 3623 | 7245 | 10302 | 12586 | 14634 | 15920 | 17205 | 18376 | 18917 | 19200 |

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
| `wandb_project` | **FLOPS_QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned** | New formal W&B project for the FLOPs-budget runs of this model. It differs from the reference run's project. |
| `wandb_run_name` | **minmax_staged_5-wsd_lr-cons_bs-lr_{x}** | Replace `{x}` with the LR as written in `lr_grid`. |

The project `FLOPS_QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned` is new; the first run creates it. Check before submitting that it does not yet contain a run with the same name; if it does, stop and ask the user; do not overwrite, resume, or rename it on your own. Do not log any run of this specification to the token-budget project `QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned`.

## Run settings

Every run uses `T = 19200` optimizer updates and a global batch size of **256 sequences per optimizer update**. The run ends after update `T`, which is the first complete update whose cumulative FLOPs reach `flops_budget = 54,199,114,460,943,089,664` (exactly equal). Record the nominal tokens (18,856,378,368, W&B `n_tokens_seen`) and the valid-token count (`n_valid_tokens_seen`) separately; do not add updates. `T` does not count gradient accumulation steps.

## Learning rate

Use a Warmup-Stable-Decay schedule computed from this run's `T = 19200`: `warmup_steps = 960` (5%), `decay_ratio = 0.2` (TorchTitan: 14400 stable updates at the **peak learning rate**, then 3840 linear decay updates to zero; update 15360 still uses the peak LR and the next update uses a lower LR), `min_lr_factor = 0`.

```yaml
lr_grid: [2e-3, 4e-3]
```

Run `minmax_staged_5` at every learning rate in `lr_grid`. Use **seed 42** for every run. This gives **2 runs** in this specification. Set `optimizer.learning_rate` to the grid value. Do not add or remove learning rates. The companion `fixed_16384` specification uses the same grid.

| Schedule ID | LR | W&B run name |
|---|---|---|
| `minmax_staged_5` | 2e-3 | `minmax_staged_5-wsd_lr-cons_bs-lr_2e-3` |
| `minmax_staged_5` | 4e-3 | `minmax_staged_5-wsd_lr-cons_bs-lr_4e-3` |

## Sequence length

The schedule was computed with the minimax method for a fixed batch size under the FLOPs budget `F` (`scheduler_compute/minimax_schedule.py --mode fixed --c1 2071871360 --c2 151424 --T 19200 --H 16384 --s-lo 1024 --ref-len 4096 --ref-batch 256 --K 5 --qs 32` with this LR shape). The table below is the script output. The schedule depends on the model through `c2/c1`, so the dense and MoE models use different schedules.

Use a zero-based update index `u`. Stage `k` uses its length for every update `start_update <= u < end_update`, for all gradient accumulation steps of the update. Stop at `u == T`.

| Stage | `start_update` | `end_update` | Updates | Sequence length | FLOPs | Nominal tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 9336 | 9336 | 2400 | 13,968,910,989,656,064,000 | 5,736,038,400 |
| 2 | 9336 | 14331 | 4995 | 3552 | 11,853,426,045,899,243,520 | 4,542,013,440 |
| 3 | 14331 | 18257 | 3926 | 5632 | 16,555,143,291,339,800,576 | 5,660,475,392 |
| 4 | 18257 | 18830 | 573 | 9312 | 4,756,174,674,185,945,088 | 1,365,958,656 |
| 5 | 18830 | 19200 | 370 | 16384 | 7,065,459,459,862,036,480 | 1,551,892,480 |
| Total | 0 | 19200 | 19200 | | 54,199,114,460,943,089,664 | 18,856,378,368 |

In the config: `seq_len_scheduler.kind = increasing`, `seq_len_scheduler.boundaries = [9336, 14331, 18257, 18830]`, `seq_len_scheduler.lengths = [2400, 3552, 5632, 9312, 16384]`, encoded in the same way as the reference run (its values are `[638, 9290, 14316, 17887]` and `[1056, 2112, 3232, 6144, 16384]`). The other `seq_len_scheduler` fields of the reference run (`length = 1024`, `min_length = 512`, `max_length = 1536`, `period_steps`, ...) belong to other scheduler kinds and do not bound the lengths of `kind = increasing`; keep them as in the reference run and check in the dry run that every update uses the length of its stage.

## Micro-batch size and throughput

Keep the reference parallelism, as in every run of the reference project: `D = 8` data-parallel replicas (`parallelism.data_parallel_replicate_degree = 8`, `data_parallel_shard_degree = 1`), no FSDP, no activation checkpointing, and no tensor, pipeline, context, or expert parallelism. Keep `D * m * A = 256`, so `m * A = 32`, where `m` is sequences per micro-batch on each GPU and `A` is gradient accumulation steps per optimizer update. `m` is constant within a stage and may change at stage boundaries.

The micro-batch sizes are chosen for speed from the finished runs of the reference project. Those runs used up to 6656 × 16 = 106,496 tokens per GPU without running out of memory, and throughput grows with the tokens per micro-batch. Each length uses the largest `m` whose micro-batch stays within that amount. The reference run used `m = [32, 32, 32, 16, 4]` for its stages `[1056, 2112, 3232, 6144, 16384]`.

| Stage | Sequence length | `m` | `A` | Tokens per GPU micro-batch |
|---:|---:|---:|---:|---:|
| 1 | 2400 | 32 | 1 | 76,800 |
| 2 | 3552 | 16 | 2 | 56,832 |
| 3 | 5632 | 16 | 2 | 90,112 |
| 4 | 9312 | 8 | 4 | 74,496 |
| 5 | 16384 | 4 | 8 | 65,536 |

1. Use these values directly; do not run a micro-batch search. Peak reserved memory above 90% of the GPU is acceptable, as in the finished runs.
2. Check each length once with a few complete optimizer updates, including optimizer-state allocation and one validation pass in `length_mode = both`. Record peak memory and input tokens per second. Only if a length runs out of memory, halve its `m` and report it. The micro-batch does not change the FLOPs count.
3. Use the same `m` per stage at both learning rates. Write the per-stage `m` into the config with the reference run's `microbatch_scheduler` encoding (`kind = piecewise_linear`, one anchor pair at each stage boundary, as in the reference run), and check in the dry run that every update uses the `m` of its stage.
4. Normalize gradients for the full global batch of 256 sequences. Do not apply the accumulation divisor twice. Include the load-balancing loss as the reference model defines it, and scale it across accumulation steps in the same way as the cross-entropy. Do not change the global batch size, the parallelism, or the schedule to fit memory; if a length does not fit at `m = 1`, report it.

Keep every other runtime setting as in the reference run, including `dataloader.num_workers`, `pin_memory`, `prefetch_factor`, `compile.enable = false`, `optimizer.implementation`, and `metrics.log_freq`. Record the peak memory and tokens per second at each length, the validation time at each length, and the estimated wall-clock time of each run, and report them to the user before starting formal runs.

## Restart

Save the completed update count, cumulative FLOPs, token count, model state, optimizer state, data position, and random-number state in each checkpoint. On restart, use the completed update count as the next index `u`, to restore the LR, the cumulative FLOPs, and the stage length and micro-batch. Check that the restored cumulative FLOPs equal the plan's value at that update. Do not advance `u` after a skipped optimizer update. Record retries and their extra FLOPs and tokens separately.

## Run checks

Before training, check for every run:

- The config has `progress_mode = flops`, `flops_c1 = 2071871360`, `flops_c2 = 151424`, `flops_budget = 54199114460943089664`, and the dry-run plan ends at `steps = 19200`.
- The stages are contiguous, start at zero, and end at `T = 19200`, with the boundaries and lengths of section "Sequence length". Every length is a multiple of 32, at least 1024, and at most 16384, and lengths do not decrease.
- Every update uses 256 sequences, and `8 * m * A = 256` at every length.
- The FLOPs total equals `flops_budget` and does not exceed `F`:

```text
C(s) = 2071871360 * s + 151424 * s**2
256 * (9336 * C(2400) + 4995 * C(3552) + 3926 * C(5632) + 573 * C(9312) + 370 * C(16384)) == 54199114460943089664  <=  F = 54199213651446988800
```

- The LR follows section "Learning rate" (for a decay schedule: first update, peak, first decrease, final update).
- The 51 validation updates and the 10 checkpoint updates match the tables in this specification.

Check the update, FLOPs, and token counts during training and after restart.

## Evaluation and output

Use the same validation data, per-validation token budget, and metrics as the reference run (section "Dataset"). Use `validator.token_intervals = 50` and remove `validator.freq`: **in FLOPs mode the 50 intervals divide `flops_budget`**, so the targets are `ceil(i * flops_budget / 50)` FLOPs for `i = 0, ..., 50`. Evaluate 51 times: once before training (`i = 0`), at 49 intermediate FLOPs targets, and once after the final update. Evaluate after the first complete update that reaches each target and record the actual update, FLOPs, and token count. Do not change `T` or the boundaries to align evaluation points. The validation updates are:

```text
0, 725, 1449, 2174, 2898, 3623, 4347, 5072, 5796, 6521, 7245, 7970, 8694, 9388, 9845, 10302, 10759, 11215, 11672, 12129, 12586, 13043, 13499, 13956, 14377, 14634, 14891, 15149, 15406, 15663, 15920, 16177, 16434, 16691, 16948, 17205, 17462, 17719, 17976, 18233, 18376, 18506, 18637, 18768, 18860, 18917, 18973, 19030, 19087, 19144, 19200
```

Keep `validator.length_mode = both`, as in the reference run: every validation evaluates the training-aligned length and the fixed length 16384, and logs `validation_metrics/loss_aligned` and `validation_metrics/loss_fixed`. The aligned length is the training length of the last completed update; the validation before training uses the length of update 0 (2400). Check the rule at the first validation after each stage change. Keep `validator.token_budget = 15320140` tokens per validation at every length. The packed validation sequences are 16384 long; check how the code cuts them at each aligned length of this schedule (2400, 3552, 5632, 9312, 16384), and record the length, `num_sequences`, `num_sequences_aligned`, and `evaluated_tokens` of every validation.

Before any micro-batch test or formal run, show the user the validation plan (FLOPs targets, updates, and lengths), with the config fields and code path that set them.

Report the validation loss as the language-model cross-entropy only, without the load-balancing loss. Log the training cross-entropy and the load-balancing loss separately. Also log the expert load statistics and the dropped-token fraction that the model code provides.

Compare `minmax_staged_5` with `fixed_16384` at the same LR by `validation_metrics/loss_fixed` (16384) at the same validation index, that is, at the same fraction of the FLOPs budget; the final validation is the main comparison. Losses at different aligned lengths are not directly comparable.

### Reproduction check

Before the first formal run, check that the setup on this server reproduces the reference run: generate the reference `staged_5` config (tokens mode, as it ran) at its own LR, train it for the first 384 updates (the first intermediate validation target is reached within them), do not log this check to any formal project, and compare validations `index = 0` and `index = 1` (`loss_aligned`, `loss_fixed`, `num_sequences`, `num_sequences_aligned`, `evaluated_tokens`) and the training loss of each update with [`958583d1`](https://wandb.ai/dynamic_seq_length/QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned/runs/958583d1dc934182b43a778297f545ca). Show the comparison to the user. The losses must agree up to numerical noise; if anything differs, stop and report it before the formal runs. Then run the dry run of this specification in FLOPs mode and show its plan next to the tables above.

Produce one configuration for each learning rate under `qwen3_a1b-flops-minmax_staged_5-wsd5_75_20_lr-constant-bs`, with the selected micro-batch values, and a launcher for the 2 runs. Record each run's input settings (including `progress_mode`, `flops_c1`, `flops_c2`, `flops_budget`), batch configuration, update count, FLOPs, token count, validation results (with length), and training time.

Prepare the configurations and hardware tests first. Start full training only when the user requests it.
