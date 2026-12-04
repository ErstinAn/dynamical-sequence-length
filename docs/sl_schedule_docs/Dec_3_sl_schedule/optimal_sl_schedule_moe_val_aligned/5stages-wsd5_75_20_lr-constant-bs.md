# qwen3_a1b-5stages-wsd5_75_20_lr-constant-bs

Use the [experiment launch prompt](finewebedu_experiment_launch_prompt.md) with this specification after the target server passes smoke.

This specification trains a **Qwen3-style MoE model with about 1B active parameters** (`QWEN3-A1B`) with the data, token budget, global batch, and checkpoint rules of the earlier MoE runs in this W&B project. **This specification has only one sequence-length setting, `fixed_16384`** (length 16384 for the whole run), under the `wsd5_75_20_lr-constant-bs` learning-rate schedule, at each learning rate in the grid below. The `staged_5` and `fixed_4096` runs of the earlier version of this specification are not part of it; do not generate or launch them. Validation follows the training length (section "Evaluation and output"), which for `fixed_16384` is always 16384.

## Model

**Take the model from the W&B reference run** (`model_spec.name = qwen3`, `model_spec.flavor = moe-1B-seqlen`, all `model_spec.model` fields, including the experts, router, load-balancing loss and its coefficient, RoPE settings with `max_seq_len = 16384`, and the initializer). This is the model of the finished `staged_5` runs that these runs are compared with, so do not change any model field.

A model config file is optional. If the launch request gives one, record its path and SHA-256, compare every model field with the reference run, and report any difference to the user; do not use it to change the model. If the launch request gives none, do not ask for one.

- Record the total and active parameter counts of the built model and report them with the dataset confirmation.
- The data are pre-tokenized with the Llama 3 tokenizer (section "Dataset"). Keep that tokenizer and data. Do not re-tokenize the data.
- If the repository cannot build the model from the reference config, report the gap. Obtain permission before changing shared code.

## Reference config

Use the complete configuration of this finished MoE W&B run of this project as the reference config, including the model:

```yaml
reference_run:
  entity: dynamic_seq_length
  project: QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned
  run_name: staged_5-wsd_lr-cons_bs-lr_4e-3
  run_id: 958583d1dc934182b43a778297f545ca
  url: https://wandb.ai/dynamic_seq_length/QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned/runs/958583d1dc934182b43a778297f545ca
```

Read it with `wandb.Api().run("dynamic_seq_length/QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned/958583d1dc934182b43a778297f545ca").config`. The project has more than one run with some names (for example two `staged_5-cons_lr-cons_bs-lr_1e-3` runs, an older one with `validator.length_mode = aligned`); always use this run ID. It uses the same LR schedule shape as this experiment (with `T = 19200`), with the 5-stage sequence-length schedule `staged_5`. Take the model, initialization, dataset, tokenizer, validation data and settings, optimizer (AdamW, betas, weight decay, gradient clipping), precision, seed, data order, checkpoint settings, and runtime settings from it. Change only these settings:

- update count `steps = 4800`, the sequence-length schedule (fixed 16384 instead of `staged_5`), and LR warmup/decay lengths for `T = 4800`;
- learning rate (grid below);
- micro-batch schedule (one length, so one micro-batch setting), and the memory settings of section "Micro-batch size, memory, and throughput";
- removal of `validator.freq` (validation by `validator.token_intervals = 50`, as in the launch prompt);
- validation sequence length: 16384 at every validation (training-aligned; section "Evaluation and output");
- W&B project, run name, and output folder.

Before generating configs, list every field you changed relative to the reference run.

**The W&B reference run is the authority** for the model, initialization, dataset, tokenizer, validation data, optimizer, and precision. If the smoke config on the target server, the launch prompt, an optional model config file, or any local default gives a different value for these, use the W&B value and report the difference. Take only the environment, job file, Slurm settings, shared storage path, and W&B credentials from the smoke record. The W&B config is a resolved record (it contains object representations such as `<function ...>` and sharding reprs); map each field to the repository's YAML format instead of copying it verbatim.

Use `qwen3_a1b-5stages-wsd5_75_20_lr-constant-bs` as the experiment group name in config filenames and output paths.

## Dataset

**Use exactly the same training and validation data as the W&B reference run. This is the most important requirement of this specification.** Check every dataset field below against the W&B reference run config, not against the smoke config, a model config file, a local file, an older config, or memory. This section overrides the data instructions of the launch prompt, including the smoke data and the public-dataset restore. Do not substitute another dataset, a re-tokenized copy, a different split, or a different training packing mode. The reference run uses:

| Item | Reference value (`config` field) |
|---|---|
| Training dataset | `dataloader.dataset = fineweb_edu_long`, `split = train`, `packing = stream` |
| Training data path | `dataloader.dataset_path = /checkpoint/optim/zhiqibu/data/seqlen_assets/data/fineweb_edu_240909_30b_v1` |
| Training manifest SHA-256 | `dataloader.expected_manifest_sha256 = 2ca374652bc4c4f0c8649d58672f30d17cac83a32d915d3d99c4c1e3a0a47da3` |
| Tokenizer | `hf_assets_path = /checkpoint/optim/zhiqibu/data/seqlen_assets/hf/llama3-tokenizer` |
| Validation data | `validator.artifact_path = /checkpoint/optim/zhiqibu/data/seqlen_assets/data/fineweb_edu_240909_val_v1/validation_packed_16384` |
| Validation manifest SHA-256 | `validator.expected_manifest_sha256 = 8652035304766d8edc00943b899d04a90ac0fb85d2322f807d4d24141950e831` |
| Validation settings | `validator.token_budget = 15320140`, `validator.token_intervals = 50`, `validator.eval_local_batch_size = 1`, `validator.eval_seq_len = 16384`, `validator.length_mode = both` (from the reference run; at 16384 the aligned and fixed validations coincide) |

`validator.dataloader.dataset` shows `c4_validation`, but the validation data come from `validator.artifact_path`. Verify which one the code actually reads.

The validation artifact is packed at 16384, which is the training length of every run in this specification, so no repacking is needed. Keep `validator.length_mode = both` as in the reference run; for `fixed_16384` both the aligned and the fixed validation use 16384 (the reference run logs 936 sequences for each at its 16384 stage).

**Confirm the dataset and the model with the user before the micro-batch tests and before any formal run.** Show the user the resolved training path, validation path, both manifest hashes (expected from W&B and computed on the server), the tokenizer path, the first few token IDs of one training batch, and the model record from section "Model" (name, flavor, parameter counts, and the comparison with a model config file if one was given). Do not start any run until the user explicitly confirms. If a path is missing on this server, a hash differs, or any field is unclear or cannot be matched to the W&B config, stop and ask the user. Do not use a fallback dataset, and do not restore or rebuild the public dataset (`Erstin/fineweb-edu-long-30b`) unless the user asks for it; a rebuilt copy must still match both manifest hashes above.

## Model initialization and model checkpoints

| Item | Value |
|---|---|
| Initialization | Random initialization with the initializer of the reference run's model. `checkpoint.initial_load_path = null`, no pretrained or seed checkpoint (`create_seed_checkpoint = false`) |
| Seed and determinism | `debug.seed = 42`, `debug.deterministic = true` (from the reference run) |
| Checkpoint saving | `checkpoint.enable = true`, `folder = checkpoint`, `export_dtype = float32`, `last_save_model_only = false`, `last_save_in_hf = false`; schedule: 10 token-based checkpoints (below) |
| Checkpoint loading | `load_step = -1`, `exclude_from_loading = []`, `initial_load_model_only = false` |

All runs start from the same initial weights (same reference model and seed 42). If an MoE kernel (for example grouped GEMM or token scatter) does not support `debug.deterministic = true`, stop and ask the user; do not turn determinism off on your own.

**Save 10 complete checkpoints at 10% increments of the token budget** (every 2,013,265,920 nominal tokens), including the final state, and keep all ten. Save each one after the first complete optimizer update whose cumulative tokens reach the target. Each checkpoint contains the model (including router and expert weights), optimizer state, data position, random-number state, completed update count, and token count. The table gives the completed update count at each checkpoint; it is the same at every learning rate:

| Schedule ID | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_16384` | 480 | 960 | 1440 | 1920 | 2400 | 2880 | 3360 | 3840 | 4320 | 4800 |

Do not change the initialization or checkpoint settings on your own. If a field is unclear in the code or the saved checkpoints differ from the table, ask the user. Record the actual update and token count of every checkpoint in the run report.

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
| `wandb_run_name` | **{sl}-wsd_lr-cons_bs-lr_{x}** | Replace `{sl}` with the schedule ID (`fixed_16384`) and `{x}` with the LR as written in `lr_grid`. |

To limit the batch, replace `null` with a positive integer. For example, `2` allows two runs to train at once.
Pending jobs do not count toward this limit. Slurm site limits still apply.

Before submitting, check whether the W&B project already contains a run with the same name. If it does, stop and ask the user; do not overwrite, resume, or rename it on your own.

## Run settings

Every run uses a global batch size of **256 sequences per optimizer update** and exactly **20,132,659,200 nominal tokens**: count `256 * 16384 = 4,194,304` tokens per optimizer update, which is W&B `n_tokens_seen`. Record the valid-token count (`n_valid_tokens_seen`) separately; do not add updates to make it reach the budget. Use nominal tokens for the checkpoint and validation targets. The token budget does not depend on the parameter count; the collaborator keeps the active parameters at about 1B.

| Schedule ID | Optimizer updates (`T`) | Warmup updates | Stable updates | Decay updates | First decay update | Stages | Sequence length |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fixed_16384` | 4800 | 240 | 3600 | 960 | 3840 | 1 | 16384 |

`T` is the total number of optimizer updates. It does not count gradient accumulation steps.

## Learning rate

Use a Warmup-Stable-Decay schedule: 5% linear warmup to the **peak learning rate**, 75% at the peak, and 20% linear decay to zero. Compute the phase lengths from the run's own `T = 4800` (table above). At the zero-based index in the column "First decay update" (3840), the run still uses the peak LR; the next update uses a lower LR.

```yaml
lr_grid: [2e-3, 4e-3]
```

Run `fixed_16384` at every learning rate in `lr_grid`. Use **seed 42** for every run. This gives **2 runs** in this specification. Set `optimizer.learning_rate` to the grid value. Do not add or remove learning rates, except under the single-LR option of the launch prompt (no sweep: constant `5e-4`, or peak `2e-3` for both decay schedules; then this specification has one run).

| Schedule ID | LR | W&B run name |
|---|---|---|
| `fixed_16384` | 2e-3 | `fixed_16384-wsd_lr-cons_bs-lr_2e-3` |
| `fixed_16384` | 4e-3 | `fixed_16384-wsd_lr-cons_bs-lr_4e-3` |

## Sequence length

Use a zero-based update index `u`. Every update `0 <= u < 4800` uses length 16384. Stop at `u == T`.

| Schedule ID | Stage | `start_update` | `end_update` | Updates | Sequence length |
|---|---:|---:|---:|---:|---:|
| `fixed_16384` | 1 | 0 | 4800 | 4800 | 16384 |

## Micro-batch size, memory, and throughput

Use pure data parallelism over the 8 GPUs as in the reference run (`parallelism.data_parallel_replicate_degree = 8`, `data_parallel_shard_degree = 1`, no tensor, pipeline, context, or expert parallelism), so there are `D = 8` data-parallel ranks. Keep `D * m * A = 256`, so `m * A = 32`, where `m` is sequences per micro-batch on each GPU and `A` is gradient accumulation steps per optimizer update.

The reference run measured length 16384 with this model on this setup: in its last stage (16384) it used `m = 4`, `A = 8`, activation checkpointing off, `compile.enable = false`, with peak memory 106.9 GiB reserved, 63.7 GiB active, 85,900 tokens per second.

| Sequence length | Used by | Starting `m` | `A` | Tokens per GPU micro-batch | Source |
|---|---|---:|---:|---:|---|
| 16384 | `fixed_16384` | 4 | 8 | 65,536 | MoE reference run, stage 5 (`microbatch_scheduler.batch_sizes` ends at 4) |

Select the micro-batch for the highest throughput, starting from the reference value:

1. **Baseline.** Run the reference setting (no FSDP, no activation checkpointing) at `m = 4`, `A = 8` with complete optimizer updates, including optimizer-state allocation and one validation pass. Measure peak memory and input tokens per second over at least 20 updates after startup. It should match the reference run; report any large difference.
2. **Larger micro-batch.** Test `m = 8`, `A = 4` in the same setting. The reference peak is already about 75 to 85% of GPU memory, so it may not fit. If it does not fit, also test `m = 8` with FSDP (`parallelism.data_parallel_shard_degree = 8`, `data_parallel_replicate_degree = 1`) without activation checkpointing. Do not test activation checkpointing unless `m = 4` does not fit.
3. **Selection.** A candidate fits when its peak reserved memory stays at most about 90% of GPU memory. Select the fastest fitting candidate, but keep the baseline unless another candidate is at least about 3% faster. If `m = 4` does not fit on this server, halve `m` and report it.
4. **One setting for all runs.** Use the same parallelism, activation-checkpointing setting, `m`, and `A` at every learning rate.
5. Write the selected memory settings, `m`, and `A` into each generated config (`microbatch_scheduler.kind = constant` with `batch_size = m`, and `training.local_batch_size = m`, or the repository's equivalent).
6. Normalize gradients for the full global batch of 256 sequences. Do not apply the accumulation divisor twice. Include the load-balancing loss as the reference model defines it, and scale it across accumulation steps in the same way as the cross-entropy. Do not change the schedule or the global batch size to fit memory; if nothing fits, report it.

**Performance comes only from the memory setting and a carefully selected micro-batch.** Keep every other runtime setting as in the reference run, including `dataloader.num_workers`, `pin_memory`, `prefetch_factor`, `compile.enable = false`, `optimizer.implementation`, and `metrics.log_freq`. Record every tested setting and `m` with its peak memory and tokens per second (or out-of-memory), the selected candidate, and the estimated wall-clock time of each run, and report them to the user before starting formal runs.

## Restart

Save the completed update count, token count, model state, optimizer state, data position, and random-number state in each checkpoint. On restart, use the completed update count as the next index `u` and to restore the LR. Do not advance `u` after a skipped optimizer update. Record retries and their extra tokens separately.

## Run checks

Before training, check for every run:

- The single interval starts at zero and ends at `T = 4800`.
- The length is 16384 at every update.
- Every update uses 256 sequences.
- The token total equals the budget:

```text
4800 * 16384 * 256 == 20_132_659_200
```

- The LR follows 240 warmup updates, 3600 stable updates at the grid peak LR, and 960 decay updates to zero (`T = 4800`; update 3840 still uses the peak LR).
- All 51 validations use length 16384.

Check the update and token counts during training and after restart.

## Evaluation and output

Use the same validation data, token budget, and metrics for all runs (section "Dataset"). Use `validator.token_intervals = 50` and remove `validator.freq`: evaluate 51 times, once before training, at 49 intermediate token targets, and once after the final update. Evaluate after the first complete update that reaches each target and record the actual count. Do not change `T` to align evaluation points.

The validation sequence length follows the training length, so every validation of `fixed_16384` uses 16384. Keep `validator.token_budget = 15320140` tokens per validation. Record the length, the number of sequences, and the evaluated tokens of every validation. Before any micro-batch test or formal run, show the user the config fields and code path that set the validation length, and confirm that it resolves to 16384.

Report the validation loss as the language-model cross-entropy only, without the load-balancing loss. Log the training cross-entropy and the load-balancing loss separately. Also log the expert load statistics and the dropped-token fraction that the model code provides.

Produce one schedule configuration (`fixed_16384`) for each learning rate under `qwen3_a1b-5stages-wsd5_75_20_lr-constant-bs`, with the selected memory settings, micro-batch, and accumulation values, and a launcher for the 2 runs. Record each run's input settings, model name and flavor, batch configuration, update count, token count, validation results, and training time.

Prepare the configurations and hardware tests first. Start full training only when the user requests it.
