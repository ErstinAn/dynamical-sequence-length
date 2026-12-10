# qwen3_a1b-fixed_8192-wsd5_75_20_lr-constant-bs

Use the [experiment launch prompt](finewebedu_experiment_launch_prompt.md) with this specification after the target server passes smoke.

This specification trains a **Qwen3-style MoE model with about 1B active parameters** (`QWEN3-A1B`) with the data, token budget, global batch, and checkpoint rules of the earlier MoE runs in this W&B project. **This specification has only one sequence-length setting, `fixed_8192`** (length 8192 for the whole run), under the `wsd5_75_20_lr-constant-bs` learning-rate schedule, at **one learning rate, 4e-3**. It adds the missing 8192 point next to the finished `fixed_4096` and `fixed_16384` runs of this project, for a direct comparison with them. **Every setting except the sequence length (and the micro-batch split, which does not change the math) must match those runs**, including validation. Its checkpoints are also used for a RULER long-context evaluation, so **checkpoint saving must be on** (`checkpoint.enable = true`, 10 checkpoints). Validation evaluates the training-aligned length 8192 and the fixed length 16384 (section "Evaluation and output").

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

- update count `steps = 9600`, the sequence-length schedule (fixed 8192 instead of `staged_5`), and LR warmup/decay lengths for `T = 9600`;
- learning rate (4e-3, section "Learning rate");
- micro-batch schedule (one length, so one micro-batch setting: `m = 16`, `A = 2` if it fits, else `m = 8`, `A = 4`; section "Micro-batch size, memory, and throughput");
- removal of `validator.freq` (validation by `validator.token_intervals = 50`, as in the launch prompt);
- validation lengths: aligned 8192 and fixed 16384 at every validation (`validator.length_mode = both`, as in the reference run; section "Evaluation and output");
- W&B project, run name, and output folder.

Keep `checkpoint.enable = true` from the reference run. Do not change it. Keep every validation field as in the reference run and the finished `fixed_4096` and `fixed_16384` runs (`length_mode = both`, `token_intervals = 50`, `token_budget = 15320140`, `eval_seq_len = 16384`).

Before generating configs, list every field you changed relative to the reference run. For how a fixed length below 16384 is written into the config (`seq_len_scheduler`, `training.seq_len`, `validator.eval_seq_len`), also compare with the finished dense run [`fixed_8192-warmup_lineardecay_lr-cons_bs-lr_2e-3`](https://wandb.ai/dynamic_seq_length/Llama3-1B-20B_Fineweb-edu_val-sl-aligned/runs/9f84118180b84cd69cd444306beac704) (`9f841181`, project `Llama3-1B-20B_Fineweb-edu_val-sl-aligned`). Use it only for these length fields; it is a dense model and ran with `--checkpoint.no-enable`, so do not copy its model or its checkpoint setting. Report the resolved length fields to the user.

**The W&B reference run is the authority** for the model, initialization, dataset, tokenizer, validation data, optimizer, and precision. If the smoke config on the target server, the launch prompt, an optional model config file, or any local default gives a different value for these, use the W&B value and report the difference. Take only the environment, job file, Slurm settings, shared storage path, and W&B credentials from the smoke record. The W&B config is a resolved record (it contains object representations such as `<function ...>` and sharding reprs); map each field to the repository's YAML format instead of copying it verbatim.

Use `qwen3_a1b-fixed_8192-wsd5_75_20_lr-constant-bs` as the experiment group name in config filenames and output paths.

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
| Validation settings | `validator.token_budget = 15320140`, `validator.token_intervals = 50`, `validator.eval_local_batch_size = 1`, `validator.eval_seq_len = 16384`, `validator.length_mode = both` (from the reference run; for `fixed_8192` the aligned validation uses 8192 and the fixed validation uses 16384) |

`validator.dataloader.dataset` shows `c4_validation`, but the validation data come from `validator.artifact_path`. Verify which one the code actually reads.

The validation artifact is packed at 16384. Keep `validator.length_mode = both` as in the reference run: the fixed validation uses the packed 16384 sequences, and the aligned validation uses length 8192. Do not repack or rebuild the validation data. Find out how the code cuts the packed 16384 sequences to 8192 for the aligned validation, and compare it with the reference run's validation records at its own stage lengths (the reference run logs 936 sequences at its 16384 stage).

**Confirm the dataset and the model with the user before the micro-batch tests and before any formal run.** Show the user the resolved training path, validation path, both manifest hashes (expected from W&B and computed on the server), the tokenizer path, the first few token IDs of one training batch, and the model record from section "Model" (name, flavor, parameter counts, and the comparison with a model config file if one was given). Do not start any run until the user explicitly confirms. If a path is missing on this server, a hash differs, or any field is unclear or cannot be matched to the W&B config, stop and ask the user. Do not use a fallback dataset, and do not restore or rebuild the public dataset (`Erstin/fineweb-edu-long-30b`) unless the user asks for it; a rebuilt copy must still match both manifest hashes above.

## Model initialization and model checkpoints

| Item | Value |
|---|---|
| Initialization | Random initialization with the initializer of the reference run's model. `checkpoint.initial_load_path = null`, no pretrained or seed checkpoint (`create_seed_checkpoint = false`) |
| Seed and determinism | `debug.seed = 42`, `debug.deterministic = true` (from the reference run) |
| Checkpoint saving | **`checkpoint.enable = true` (required)**, `folder = checkpoint`, `export_dtype = float32`, `last_save_model_only = false`, `last_save_in_hf = false`; schedule: 10 token-based checkpoints (below) |
| Checkpoint loading | `load_step = -1`, `exclude_from_loading = []`, `initial_load_model_only = false` |

All runs start from the same initial weights (same reference model and seed 42). If an MoE kernel (for example grouped GEMM or token scatter) does not support `debug.deterministic = true`, stop and ask the user; do not turn determinism off on your own.

> **Checkpoint saving is required. Set `checkpoint.enable = true` and save all 10 checkpoints.** These checkpoints are evaluated after training (RULER at 8192, next to the `fixed_4096` and `fixed_16384` runs). A run without its 10 saved checkpoints is a failed run, even if training finishes. Some earlier runs in these projects were launched with `--checkpoint.no-enable`; never pass that flag, and check the resolved config and the job command for it before launch.

**Save 10 complete checkpoints at 10% increments of the token budget** (every 2,013,265,920 nominal tokens), including the final state, and keep all ten. Save each one after the first complete optimizer update whose cumulative tokens reach the target. Each checkpoint contains the model (including router and expert weights), optimizer state, data position, random-number state, completed update count, and token count. The table gives the completed update count at each checkpoint; it is the same at every learning rate:

| Schedule ID | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_8192` | 960 | 1920 | 2880 | 3840 | 4800 | 5760 | 6720 | 7680 | 8640 | 9600 |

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
| `wandb_run_name` | **{sl}-wsd_lr-cons_bs-lr_{x}** | Replace `{sl}` with the schedule ID (`fixed_8192`) and `{x}` with the LR as written in `learning_rate` (`fixed_8192-wsd_lr-cons_bs-lr_4e-3`). |

To limit the batch, replace `null` with a positive integer. For example, `2` allows two runs to train at once.
Pending jobs do not count toward this limit. Slurm site limits still apply.

Before submitting, check whether the W&B project already contains a run with the same name. If it does, stop and ask the user; do not overwrite, resume, or rename it on your own.

## Run settings

Every run uses a global batch size of **256 sequences per optimizer update** and exactly **20,132,659,200 nominal tokens**: count `256 * 8192 = 2,097,152` tokens per optimizer update, which is W&B `n_tokens_seen`. Record the valid-token count (`n_valid_tokens_seen`) separately; do not add updates to make it reach the budget. Use nominal tokens for the checkpoint and validation targets. The token budget does not depend on the parameter count; the collaborator keeps the active parameters at about 1B.

| Schedule ID | Optimizer updates (`T`) | Warmup updates | Stable updates | Decay updates | First decay update | Stages | Sequence length |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fixed_8192` | 9600 | 480 | 7200 | 1920 | 7680 | 1 | 8192 |

`T` is the total number of optimizer updates. It does not count gradient accumulation steps.

## Learning rate

Use a Warmup-Stable-Decay schedule: 5% linear warmup to the **peak learning rate**, 75% at the peak, and 20% linear decay to zero. Compute the phase lengths from the run's own `T = 9600` (table above). At the zero-based index in the column "First decay update" (7680), the run still uses the peak LR; the next update uses a lower LR.

```yaml
learning_rate: 4e-3
```

Run `fixed_8192` at this one learning rate. It is the learning rate of the `baseline` runs of this project with the same LR schedule at the other sequence lengths. Use **seed 42**. This gives **1 run** in this specification. Set `optimizer.learning_rate = 4e-3`. Do not add learning rates.

| Schedule ID | LR | W&B run name |
|---|---|---|
| `fixed_8192` | 4e-3 | `fixed_8192-wsd_lr-cons_bs-lr_4e-3` |

## Sequence length

Use a zero-based update index `u`. Every update `0 <= u < 9600` uses length 8192. Stop at `u == T`.

| Schedule ID | Stage | `start_update` | `end_update` | Updates | Sequence length |
|---|---:|---:|---:|---:|---:|
| `fixed_8192` | 1 | 0 | 9600 | 9600 | 8192 |

## Micro-batch size, memory, and throughput

Use pure data parallelism over the 8 GPUs as in the reference run (`parallelism.data_parallel_replicate_degree = 8`, `data_parallel_shard_degree = 1`, no tensor, pipeline, context, or expert parallelism), so there are `D = 8` data-parallel ranks. Keep `D * m * A = 256`, so `m * A = 32`, where `m` is sequences per micro-batch on each GPU and `A` is gradient accumulation steps per optimizer update.

The finished fixed-length runs of this project used 65,536 tokens per GPU micro-batch: `fixed_4096` at `m = 16`, `A = 2` (about 93,000 tokens per second per GPU, 7.7 hours per run) and `fixed_16384` at `m = 4`, `A = 8` (about 86,000 tokens per second per GPU, 8.2 hours per run), with activation checkpointing off and `compile.enable = false`. The largest micro-batch in the finished runs is 106,496 tokens per GPU (`minmax_staged_5`). For speed, first try a larger micro-batch at 8192.

| Option | Sequence length | `m` | `A` | Tokens per GPU micro-batch | Use |
|---|---:|---:|---:|---:|---|
| 1 (try first) | 8192 | 16 | 2 | 131,072 | Use it if it fits and is faster than option 2 |
| 2 (fallback) | 8192 | 8 | 4 | 65,536 | Same tokens per micro-batch as the finished `fixed_4096` and `fixed_16384` runs |

Do not run a wider micro-batch search. The micro-batch split changes only memory and speed, not the result: the global batch stays 256 sequences. Keep pure data parallelism without FSDP or activation checkpointing, as in all finished runs. Peak reserved memory above 90% of the GPU is acceptable.

1. Test option 1 with a few complete optimizer updates, including optimizer-state allocation, one checkpoint save (delete this test checkpoint afterwards), and one validation pass in `length_mode = both` (8192 and 16384). Record peak memory and input tokens per second. If it runs out of memory, or is not faster than option 2, test option 2 in the same way and use it. Report both results and the choice to the user. Do not turn on FSDP or activation checkpointing, and do not go below option 2 without asking the user.
2. Write `m` and `A` into the generated config (`microbatch_scheduler.kind = constant` with `batch_size = m`, and `training.local_batch_size = m`, or the repository's equivalent).
3. Normalize gradients for the full global batch of 256 sequences. Do not apply the accumulation divisor twice. Include the load-balancing loss as the reference model defines it, and scale it across accumulation steps in the same way as the cross-entropy. Do not change the schedule or the global batch size to fit memory; if nothing fits, report it.

Keep every other runtime setting as in the reference run, including `dataloader.num_workers`, `pin_memory`, `prefetch_factor`, `compile.enable = false`, `optimizer.implementation`, and `metrics.log_freq`. Record the peak memory and tokens per second, and the estimated wall-clock time of each run, and report them to the user before starting formal runs. Expect about 8 hours per run on 8 H200 GPUs, like the finished fixed-length runs; report it if the estimate is much longer.

## Restart

Save the completed update count, token count, model state, optimizer state, data position, and random-number state in each checkpoint. On restart, use the completed update count as the next index `u` and to restore the LR. Do not advance `u` after a skipped optimizer update. Record retries and their extra tokens separately.

## Run checks

Before training, check for every run:

- The single interval starts at zero and ends at `T = 9600`.
- The length is 8192 at every update.
- Every update uses 256 sequences.
- The token total equals the budget:

```text
9600 * 8192 * 256 == 20_132_659_200
```

- The LR follows 480 warmup updates, 7200 stable updates at the peak LR 4e-3, and 1920 decay updates to zero (`T = 9600`; update 7680 still uses the peak LR).
- All 51 validations evaluate the aligned length 8192 and the fixed length 16384.
- `checkpoint.enable = true` in the resolved config, and `--checkpoint.no-enable` is not in the job command.
- The planned checkpoint updates equal the checkpoint table, and no checkpoint is deleted (`keep_latest_k = 0`).

Check the update and token counts during training and after restart. After each checkpoint update, check that the checkpoint folder exists and is complete; if a save fails, stop the run and report it.

## Evaluation and output

Use the same validation data, token budget, and metrics for all runs (section "Dataset"). Use `validator.token_intervals = 50` and remove `validator.freq`: evaluate 51 times, once before training, at 49 intermediate token targets, and once after the final update. Evaluate after the first complete update that reaches each target and record the actual count. Do not change `T` to align evaluation points.

Keep `validator.length_mode = both`: every validation evaluates the training-aligned length 8192 and the fixed length 16384, and logs `validation_metrics/loss_aligned` and `validation_metrics/loss_fixed`. Keep `validator.token_budget = 15320140` tokens per validation at both lengths. Record the length, `num_sequences`, `num_sequences_aligned`, and `evaluated_tokens` of every validation. Before any micro-batch test or formal run, show the user the config fields and code path that set the two validation lengths, and confirm that they resolve to 8192 and 16384.

These are the same validation settings as the finished `fixed_4096` and `fixed_16384` runs (`fixed_4096` validates at 4096 and 16384). Compare `fixed_8192` with them at the same LR schedule by `validation_metrics/loss_fixed` (16384); losses at different aligned lengths are not directly comparable.

Report the validation loss as the language-model cross-entropy only, without the load-balancing loss. Log the training cross-entropy and the load-balancing loss separately. Also log the expert load statistics and the dropped-token fraction that the model code provides.

Produce one schedule configuration (`fixed_8192`, LR 4e-3) under `qwen3_a1b-fixed_8192-wsd5_75_20_lr-constant-bs`, with the selected memory settings, micro-batch, and accumulation values, and a launcher for the 1 run. Record the run's input settings, model name and flavor, batch configuration, update count, token count, the update and token count of each checkpoint, validation results (with length), the path of each checkpoint, and training time.

Prepare the configurations and hardware tests first. Start full training only when the user requests it.
