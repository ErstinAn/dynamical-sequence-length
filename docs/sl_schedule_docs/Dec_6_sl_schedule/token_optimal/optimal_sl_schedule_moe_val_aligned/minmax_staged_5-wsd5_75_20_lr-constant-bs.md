# qwen3_a1b-minmax_staged_5-wsd5_75_20_lr-constant-bs

Use the [experiment launch prompt](finewebedu_experiment_launch_prompt.md) with this specification after the target server passes smoke.

This specification trains a **Qwen3-style MoE model with about 1B active parameters** (`QWEN3-A1B`) with the **minimax 5-stage sequence-length schedule `minmax_staged_5`** under the `wsd5_75_20_lr-constant-bs` learning-rate schedule, at each learning rate in the grid below. Everything except the stage boundaries and lengths, the per-stage micro-batch sizes, and the learning rate is taken from the finished W&B run `staged_5-wsd_lr-cons_bs-lr_4e-3`, which trained the earlier 5-stage schedule `staged_5` with the same LR schedule. The prefix `minmax_` separates the new runs from the existing `staged_5` runs in the same W&B project; the two schedules are compared at equal learning rates (section "Learning rate").

## Reference config

Use the complete configuration of this finished W&B run as the reference config:

```yaml
reference_run:
  entity: dynamic_seq_length
  project: QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned
  run_name: staged_5-wsd_lr-cons_bs-lr_4e-3
  run_id: 958583d1dc934182b43a778297f545ca
  url: https://wandb.ai/dynamic_seq_length/QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned/runs/958583d1dc934182b43a778297f545ca
```

Read it with `wandb.Api().run("dynamic_seq_length/QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned/958583d1dc934182b43a778297f545ca").config`. The project has more than one run with some names (for example an older run of the same name with `validator.length_mode = aligned`); always use this run ID. It ran `T = 19200` updates with global batch 256 and finished at `n_tokens_seen = 20,132,659,200`, with `seq_len_scheduler.kind = increasing` (boundaries `[638, 9290, 14316, 17887]`, lengths `[1056, 2112, 3232, 6144, 16384]`), `warmup_steps = 960`, `decay_ratio = 0.2`, `min_lr_factor = 0`, `validator.length_mode = both`, and activation checkpointing off. Take the model, initialization, dataset, tokenizer, validation data and settings, optimizer (AdamW, betas, weight decay, gradient clipping), precision, seed, data order, checkpoint settings, process layout, and runtime settings from it. Change only these settings:

- the stage boundaries and stage lengths (`seq_len_scheduler.boundaries`, `seq_len_scheduler.lengths`; section "Sequence length"), keeping `seq_len_scheduler.kind = increasing`;
- the micro-batch size of each stage (section "Micro-batch size and throughput");
- the learning rate (grid below);
- removal of `validator.freq` (validation by `validator.token_intervals = 50`, as in the launch prompt);
- W&B run name and output folder.

Keep `training.steps = 19200`, the global batch of 256 sequences, `training.seq_len = 16384`, the token budget, the LR schedule shape, and `validator.length_mode = both`. Before generating configs, list every field you changed relative to the reference run.

**The W&B reference run is the authority** for the model, initialization, dataset, tokenizer, validation data, optimizer, and precision. If the smoke config on the target server, the launch prompt, or any local default gives a different value, use the W&B value and report the difference. Take only the environment, job file, Slurm settings, shared storage path, and W&B credentials from the smoke record. The W&B config is a resolved record (it contains object representations such as `<function ...>` and sharding reprs); map each field to the repository's YAML format instead of copying it verbatim.

Use `qwen3_a1b-minmax_staged_5-wsd5_75_20_lr-constant-bs` as the experiment group name in config filenames and output paths.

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
| Validation settings | `validator.token_budget = 15320140`, `validator.token_intervals = 50`, `validator.eval_local_batch_size = 1`, `validator.eval_seq_len = 16384`, `validator.length_mode = both` |

`validator.dataloader.dataset` shows `c4_validation`, but the validation data come from `validator.artifact_path`. Verify which one the code actually reads.

**Confirm the dataset and the model with the user before the micro-batch tests and before any formal run.** Show the user the resolved training path, validation path, both manifest hashes (expected from W&B and computed on the server), the tokenizer path, and the first few token IDs of one training batch, and the model record from section "Model". Do not start any run until the user explicitly confirms. If a path is missing on this server, a hash differs, or any field is unclear or cannot be matched to the W&B config, stop and ask the user. Do not use a fallback dataset, and do not restore or rebuild the public dataset (`Erstin/fineweb-edu-long-30b`) unless the user asks for it.

## Model initialization and model checkpoints

| Item | Value |
|---|---|
| Initialization | Random initialization, `checkpoint.initial_load_path = null`, no pretrained or seed checkpoint (`create_seed_checkpoint = false`) |
| Seed and determinism | `debug.seed = 42`, `debug.deterministic = true` (from the reference run) |
| Checkpoint saving | `checkpoint.enable = true`, as in the reference run; schedule: 10 token-based checkpoints (below) |

**Save 10 complete checkpoints at 10% increments of the token budget** (every 2,013,265,920 nominal tokens), including the final state, and keep all ten. Save each one after the first complete optimizer update whose cumulative tokens reach the target. Each checkpoint contains the model (including router and expert weights), optimizer state, data position, random-number state, completed update count, and token count. The completed update count at each checkpoint is the same at every learning rate:

| Schedule ID | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `minmax_staged_5` | 3322 | 6643 | 9575 | 11675 | 13776 | 15146 | 16400 | 17653 | 18671 | 19200 |

If an MoE kernel does not support `debug.deterministic = true`, stop and ask the user; do not turn determinism off on your own. Record the actual update and token count of every checkpoint in the run report.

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
| `wandb_project` | **QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned** | Formal W&B project, the same as the reference run. |
| `wandb_run_name` | **minmax_staged_5-wsd_lr-cons_bs-lr_{x}** | Replace `{x}` with the LR as written in `lr_grid`. Keep the prefix `minmax_`. |

Before submitting, check whether the W&B project already contains a run with the same name. If it does, stop and ask the user; do not overwrite, resume, or rename it on your own.

## Run settings

Every run uses `T = 19200` optimizer updates, a global batch size of **256 sequences per optimizer update**, and exactly **20,132,659,200 nominal tokens**: count `256 * L` tokens per update, where `L` is the update's sequence length; this is W&B `n_tokens_seen`. Record the valid-token count (`n_valid_tokens_seen`) separately; do not add updates to make it reach the budget. Use nominal tokens for the checkpoint and validation targets. `T` does not count gradient accumulation steps.

## Learning rate

Use a Warmup-Stable-Decay schedule as in the reference run: 5% linear warmup (960 updates) to the **peak learning rate**, 75% at the peak (14,400 updates), and 20% linear decay to zero (3,840 updates). Update 15,360 (zero-based) still uses the peak LR; the next update uses a lower LR.

```yaml
lr_grid: [2e-3, 4e-3]
```

Run `minmax_staged_5` at every learning rate in `lr_grid`. Use **seed 42** for every run. This gives **2 runs** in this specification. Set `optimizer.learning_rate` to the grid value. Do not add or remove learning rates; the single-LR option of the launch prompt does not apply to this specification.

| Schedule ID | LR | W&B run name | Existing `staged_5` run at this LR (for comparison) |
|---|---|---|---|
| `minmax_staged_5` | 2e-3 | `minmax_staged_5-wsd_lr-cons_bs-lr_2e-3` | `staged_5-wsd_lr-cons_bs-lr_2e-3`: finished (`1160b2a3`) |
| `minmax_staged_5` | 4e-3 | `minmax_staged_5-wsd_lr-cons_bs-lr_4e-3` | `staged_5-wsd_lr-cons_bs-lr_4e-3`: finished (`958583d1`) |

## Sequence length

The schedule was computed with the minimax method for a fixed batch size under a token budget (`scheduler_compute/minimax_schedule.py --mode fixed --c1 7414710272 --c2 0 --T 19200 --H 16384 --s-lo 1024 --ref-len 4096 --ref-batch 256 --K 5 --qs 32` with this LR shape; with `--c2 0` the value of `--c1` does not change the schedule). Under a token budget the script moves a few stage boundaries by at most 40 updates so that the schedule uses the budget exactly (`stage_quality.exact_token_budget` in its output); the table below is the script output. The same schedule is used for the dense and the MoE model, because a token budget does not depend on the model's FLOPs.

Use a zero-based update index `u`. Stage `k` uses its length for every update `start_update <= u < end_update`, for all gradient accumulation steps of the update. Stop at `u == T`.

| Stage | `start_update` | `end_update` | Updates | Sequence length | Tokens |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 8905 | 8905 | 2368 | 5,398,282,240 |
| 2 | 8905 | 14063 | 5158 | 3744 | 4,943,757,312 |
| 3 | 14063 | 18177 | 4114 | 6272 | 6,605,570,048 |
| 4 | 18177 | 18785 | 608 | 9280 | 1,444,413,440 |
| 5 | 18785 | 19200 | 415 | 16384 | 1,740,636,160 |
| Total | 0 | 19200 | 19200 | | 20,132,659,200 |

In the config: `seq_len_scheduler.kind = increasing`, `seq_len_scheduler.boundaries = [8905, 14063, 18177, 18785]`, `seq_len_scheduler.lengths = [2368, 3744, 6272, 9280, 16384]`, encoded in the same way as the reference run (its values are `[638, 9290, 14316, 17887]` and `[1056, 2112, 3232, 6144, 16384]`). For comparison, the existing `staged_5` schedule has stages starting at updates `[0, 638, 9290, 14316, 17887]` with lengths `[1056, 2112, 3232, 6144, 16384]`.

## Micro-batch size and throughput

Keep the reference parallelism, as in every run of this W&B project: `D = 8` data-parallel replicas (`parallelism.data_parallel_replicate_degree = 8`, `data_parallel_shard_degree = 1`), no FSDP, no activation checkpointing, and no tensor, pipeline, context, or expert parallelism. Keep `D * m * A = 256`, so `m * A = 32`, where `m` is sequences per micro-batch on each GPU and `A` is gradient accumulation steps per optimizer update. `m` is constant within a stage and may change at stage boundaries.

The micro-batch sizes are chosen for speed from the finished runs of this project. Those runs used up to the largest reference micro-batch, 6656 × 16 = 106,496 tokens per GPU, without running out of memory, and throughput grows with the tokens per micro-batch. Each stage uses the largest `m` whose micro-batch stays within that amount. The reference run used `m = [32, 32, 32, 16, 4]` for its stages `[1056, 2112, 3232, 6144, 16384]`.

| Stage | Sequence length | `m` | `A` | Tokens per GPU micro-batch |
|---:|---:|---:|---:|---:|
| 1 | 2368 | 32 | 1 | 75,776 |
| 2 | 3744 | 16 | 2 | 59,904 |
| 3 | 6272 | 16 | 2 | 100,352 |
| 4 | 9280 | 8 | 4 | 74,240 |
| 5 | 16384 | 4 | 8 | 65,536 |

1. Use these values directly; do not run a micro-batch search. Peak reserved memory above 90% of the GPU is acceptable, as in the finished runs.
2. Check each length once with a few complete optimizer updates, including optimizer-state allocation and one validation pass in `length_mode = both`. Record peak memory and input tokens per second. Only if a length runs out of memory, halve its `m` and report it.
3. Use the same `m` per stage at both learning rates. Write the per-stage `m` into the config with the reference run's `microbatch_scheduler` encoding (`kind = piecewise_linear`, one anchor pair at each stage boundary, as in the reference run), and check in the dry run that every update uses the `m` of its stage.
4. Normalize gradients for the full global batch of 256 sequences. Do not apply the accumulation divisor twice. Include the load-balancing loss as the reference model defines it, and scale it across accumulation steps in the same way as the cross-entropy. Do not change the global batch size, the parallelism, or the schedule to fit memory; if a length does not fit at `m = 1`, report it.

Keep every other runtime setting as in the reference run, including `dataloader.num_workers`, `pin_memory`, `prefetch_factor`, `compile.enable = false`, `optimizer.implementation`, and `metrics.log_freq`. Record the peak memory and tokens per second at each length, the validation time at each length, and the estimated wall-clock time of each run, and report them to the user before starting formal runs.

## Restart

Save the completed update count, token count, model state, optimizer state, data position, and random-number state in each checkpoint. On restart, use the completed update count as the next index `u`, to restore the LR and to select the stage length and micro-batch. Do not advance `u` after a skipped optimizer update. Record retries and their extra tokens separately.

## Run checks

Before training, check for every run:

- The stages are contiguous, start at zero, and end at `T = 19200`, with the boundaries and lengths of section "Sequence length".
- Every length is a multiple of 32, at least 1024, and at most 16384, and lengths do not decrease.
- Every update uses 256 sequences, and `8 * m * A = 256` at every stage.
- The token total equals the budget:

```text
256 * (8905 * 2368 + 5158 * 3744 + 4114 * 6272 + 608 * 9280 + 415 * 16384) == 20_132_659_200
```

- The LR follows 960 warmup updates, 14,400 stable updates at the grid peak LR, and 3,840 decay updates to zero (update 15,360 still uses the peak LR).
- All 51 validations use the lengths in section "Evaluation and output".

Check the update and token counts during training and after restart.

## Evaluation and output

Use the same validation data, token budget, and metrics as the reference run (section "Dataset"). Use `validator.token_intervals = 50` and remove `validator.freq`: evaluate 51 times, once before training, at 49 intermediate token targets (every 402,653,184 tokens), and once after the final update. Evaluate after the first complete update that reaches each target and record the actual count. Do not change `T` or the boundaries to align evaluation points.

Keep `validator.length_mode = both`, as in the reference run: every validation evaluates the training-aligned length and the fixed length 16384, and logs `validation_metrics/loss_aligned` and `validation_metrics/loss_fixed`. The aligned length is the training length of the last completed update; the validation before training uses the length of update 0 (2368). No validation target falls exactly on a stage boundary except the final one; still check the rule at the first validation after each stage change. Keep `validator.token_budget = 15320140` tokens per validation at every length. The packed validation sequences are 16384 long; check how the code cuts them at each aligned length of this schedule (2368, 3744, 6272, 9280, 16384), compare with the reference run's validation records at its own stage lengths, and record the length, `num_sequences`, `num_sequences_aligned`, and `evaluated_tokens` of every validation.

Before any micro-batch test or formal run, show the user the validation plan: aligned length at the initial validation, at each stage, and at the final validation, with the config fields and code path that set them.

Report the validation loss as the language-model cross-entropy only, without the load-balancing loss. Log the training cross-entropy and the load-balancing loss separately. Also log the expert load statistics and the dropped-token fraction that the model code provides.

Compare `minmax_staged_5` with `staged_5` at the same LR by `validation_metrics/loss_fixed` (16384); losses at different aligned lengths are not directly comparable.

### Reproduction check

Before the first formal run, check that the setup on this server reproduces the reference run: generate the reference `staged_5` config at its own LR, train it for the first 384 updates (the first intermediate validation target is reached within them), do not log this check to the formal project, and compare validations `index = 0` and `index = 1` (`loss_aligned`, `loss_fixed`, `num_sequences`, `num_sequences_aligned`, `evaluated_tokens`) and the training loss of each update with [`958583d1`](https://wandb.ai/dynamic_seq_length/QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned/runs/958583d1dc934182b43a778297f545ca). Show the comparison to the user. The losses must agree up to numerical noise; if anything differs, stop and report it before the formal runs.

Produce one configuration for each learning rate under `qwen3_a1b-minmax_staged_5-wsd5_75_20_lr-constant-bs`, with the selected micro-batch values, and a launcher for the 2 runs. Record each run's input settings, batch configuration, update count, token count, validation results (with length), and training time.

Prepare the configurations and hardware tests first. Start full training only when the user requests it.
