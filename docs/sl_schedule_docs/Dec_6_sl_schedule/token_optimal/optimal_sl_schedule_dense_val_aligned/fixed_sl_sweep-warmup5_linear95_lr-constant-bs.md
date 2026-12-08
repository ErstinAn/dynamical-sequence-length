# llama3_1b-fixed_sl_sweep-valaligned-warmup5_linear95_lr-constant-bs

Use the [experiment launch prompt](Nov25_dense_experiment_launch_prompt.md) with this specification after the target server passes smoke.

This specification sweeps the **fixed training sequence length** of the dense **Llama 3 1B** model under the `warmup5_linear95_lr-constant-bs` learning-rate schedule. It trains three settings, `fixed_2048`, `fixed_8192`, and `fixed_32768`, each with one length for the whole run. `fixed_8192` and `fixed_32768` use the peak LR `4e-3`; `fixed_2048` uses `1e-3` (section "Learning rate"). Model, data, token budget, global batch, LR schedule, and validation rule are those of the finished validation-aligned run `fixed_4096-warmup_lineardecay_lr-cons_bs-lr_4e-3`, which is the 4096 point of the sweep and **is not trained again**.

Two settings go beyond the reference run and need the launcher's confirmation before `fixed_32768` is prepared: length 32768 exceeds the model's RoPE `max_seq_len = 16384`, which must be raised to 32768 (section "Model"), and validation at 32768 is longer than the packed validation sequences (section "Evaluation and output").

## Reference config

Use the complete configuration of this finished W&B run as the reference config:

```yaml
reference_run:
  entity: dynamic_seq_length
  project: Llama3-1B-20B_Fineweb-edu_val-sl-aligned
  run_name: fixed_4096-warmup_lineardecay_lr-cons_bs-lr_4e-3
  run_id: cbd3c61ecba24c3f835a899f07110e87
  url: https://wandb.ai/dynamic_seq_length/Llama3-1B-20B_Fineweb-edu_val-sl-aligned/runs/cbd3c61ecba24c3f835a899f07110e87
```

Read it with `wandb.Api().run("dynamic_seq_length/Llama3-1B-20B_Fineweb-edu_val-sl-aligned/cbd3c61ecba24c3f835a899f07110e87").config`. It ran `T = 19200` updates at length 4096 (`seq_len_scheduler.kind = constant`, `seq_len_scheduler.length = 4096`), peak LR `4e-3`, 960 warmup updates, `decay_ratio = 0.95`, `min_lr_factor = 0`, `m = 8` (`microbatch_scheduler.batch_size = 8`), `A = 4`, activation checkpointing off, and validation with `validator.length_mode = both` (training-aligned and fixed 16384). It finished at `n_tokens_seen = 20,132,659,200`. Take the 1B Llama 3 model, initialization, dataset, tokenizer, validation data and settings, optimizer (AdamW, betas, weight decay, gradient clipping), precision, process layout, seeds, and runtime settings from it. Change only these settings:

- update count `training.steps`, the constant sequence length (`seq_len_scheduler.length`), and LR warmup length for each `T` (section "Run settings");
- the peak LR of `fixed_2048` (`1e-3`; section "Learning rate");
- micro-batch size and accumulation for each length (section "Micro-batch size and throughput");
- for `fixed_32768` only: the length limits that must hold 32768 (`training.seq_len`, the RoPE `max_seq_len`; section "Model"), and the validation length handling (section "Evaluation and output");
- W&B run name and output folder.

Keep all other settings the same across runs, including `validator.token_intervals = 50` and `validator.length_mode = both`. `optimizer.learning_rate` is the run's LR (section "Learning rate"). Before generating configs, list every field you changed relative to the reference run.

**The W&B reference run is the authority** for the model, initialization, dataset, tokenizer, validation data, optimizer, and precision. If the smoke config on the target server, the launch prompt, or any local default gives a different value, use the W&B value and report the difference. Take only the environment, job file, Slurm settings, shared storage path, and W&B credentials from the smoke record. The W&B config is a resolved record (it contains object representations such as `<function ...>` and sharding reprs); map each field to the repository's YAML format instead of copying it verbatim.

Use `llama3_1b-fixed_sl_sweep-valaligned-warmup5_linear95_lr-constant-bs` as the experiment group name in config filenames and output paths.

## Dataset

**Use exactly the same training and validation data as the W&B reference run. This is the most important requirement of this specification.** Check every dataset field below against the W&B reference run config, not against the smoke config, a local file, an older config, or memory. This section overrides the data instructions of the launch prompt, including the smoke data and the public-dataset restore. Do not substitute another dataset, a re-tokenized copy, a different split, or a different training packing mode. The reference run uses:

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

**Confirm the dataset with the user before the micro-batch tests and before any formal run.** Show the user the resolved training path, validation path, both manifest hashes (expected from W&B and computed on the server), the tokenizer path, and the first few token IDs of one training batch. Do not start any run until the user explicitly confirms. If a path is missing on this server, a hash differs, or any field is unclear or cannot be matched to the W&B config, stop and ask the user. Do not use a fallback dataset, and do not restore or rebuild the public dataset (`Erstin/fineweb-edu-long-30b`) unless the user asks for it; a rebuilt copy must still match both manifest hashes above.

## Model

Use the model of the reference run unchanged (`model_spec.name = llama3`, `model_spec.flavor = 1B`, all `model_spec.model` fields), with one exception for `fixed_32768`.

The reference RoPE settings are `theta = 500000`, `scaling = llama`, `scaling_factor = 8`, `original_max_position_embeddings = 8192`, and `max_seq_len = 16384`; `training.seq_len = 16384`. For `fixed_2048` and `fixed_8192`, keep all of them. For `fixed_32768`:

1. `fixed_32768` needs the RoPE `max_seq_len` and `training.seq_len` set to 32768. Keep `theta`, `scaling`, `scaling_factor`, `original_max_position_embeddings`, and every other model field unchanged.
2. First, find in the code what `max_seq_len` changes: only the size of the precomputed RoPE table, or also the rotation frequencies or the scaling. Find also every other limit that must allow 32768 (for example attention masks, the data loader, or the validation code).
3. **Stop and ask the person who launches the runs before making this change.** Show them the fields you will change (old and new value), the code path, and whether the RoPE values at positions 0 to 16383 stay identical to those of the reference model. Do not generate the `fixed_32768` config, test its micro-batch, or launch it until they confirm. `fixed_2048` and `fixed_8192` do not wait for this answer.
4. After the change, check that the RoPE values at positions 0 to 16383 match the reference model, and show the check. If the code cannot train at 32768 without changing the frequencies, the scaling, or shared code, report it and obtain permission before changing anything.

## Model initialization and model checkpoints

| Item | Value |
|---|---|
| Initialization | `checkpoint.initial_load_path = null`: train from random initialization, no pretrained or seed checkpoint (`create_seed_checkpoint = false`) |
| Seed and determinism | `debug.seed = 42`, `debug.deterministic = true` |
| Checkpoint saving | `checkpoint.enable = false`, as in the reference run and as the launch prompt requires for this batch. No checkpoint is written. |

Do not change the initialization or checkpoint settings on your own. If a field is unclear in the code, ask the user.

## Default hardware

Use the same allocation for smoke and each formal run. Change it only at the user's request.

```yaml
num_nodes: 1
gpus_per_node: 8
num_gpus: 8
gpu_type: H200
```

Get all other training settings from the reference config.

## Submission settings

| Field | Value | Use |
|---|---|---|
| `max_concurrent_runs` | `null` | Optional limit across this batch. Omitted or null means no user limit. |
| `wandb_entity` | **dynamic_seq_length** | Confirmed W&B entity for the formal runs. |
| `wandb_project` | **Llama3-1B-20B_Fineweb-edu_val-sl-aligned** | Formal W&B project, the same as the reference run. |
| `wandb_run_name` | **{sl}-warmup_lineardecay_lr-cons_bs-lr_{x}** | Replace `{sl}` with the schedule ID and `{x}` with the run's LR (section "Learning rate"). |

To limit the batch, replace `null` with a positive integer. For example, `2` allows two runs to train at once.
Pending jobs do not count toward this limit. Slurm site limits still apply.

Before submitting, check whether the W&B project already contains a run with the same name. If it does, stop and ask the user; do not overwrite, resume, or rename it on your own.

## Run settings

Every run uses a global batch size of **256 sequences per optimizer update** and exactly **20,132,659,200 nominal tokens**: count `256 * sequence_length` per optimizer update, which is W&B `n_tokens_seen`. Record the valid-token count (`n_valid_tokens_seen`) separately; do not add updates to make it reach the budget. Use nominal tokens for the validation targets. The update count is `T = 20,132,659,200 / (256 * L)`.

| Schedule ID | Sequence length `L` | Tokens per update | Optimizer updates (`T`) | Warmup updates (`W`, 5%) | Decay updates (95%) | Updates per validation interval |
|---|---:|---:|---:|---:|---:|---:|
| `fixed_2048` | 2048 | 524,288 | 38400 | 1920 | 36480 | 768 |
| `fixed_4096` (reference, not trained) | 4096 | 1,048,576 | 19200 | 960 | 18240 | 384 |
| `fixed_8192` | 8192 | 2,097,152 | 9600 | 480 | 9120 | 192 |
| `fixed_32768` | 32768 | 8,388,608 | 2400 | 120 | 2280 | 48 |

`T` is the total number of optimizer updates. It does not count gradient accumulation steps. Every validation target falls exactly on an update boundary.

## Learning rate

Use 5% linear warmup to the **peak learning rate**, then 95% linear decay to zero, as in the reference run (`lr_scheduler.decay_type = linear`, `decay_ratio = 0.95`, `min_lr_factor = 0`). Set `lr_scheduler.warmup_steps` to `W` of the run's own `T` (table above).

This specification gives one LR per schedule instead of a grid:

```yaml
lr_per_schedule: {fixed_2048: 1e-3, fixed_8192: 4e-3, fixed_32768: 4e-3}
```

`fixed_2048` uses `1e-3` because short sequences at peak LR `4e-3` diverged in this project: `staged_5` with linear decay and with WSD at `4e-3` diverged near the end of warmup while training at lengths 2112 to 2688, whereas `fixed_4096` at `4e-3` finished normally. `fixed_4096` at `1e-3` (`91ecd134`, finished) is the comparison run for `fixed_2048`. If a run diverges (training loss rising for several hundred updates, gradient norm growing by an order of magnitude, or non-finite loss), stop it and report it; do not restart it with another LR on your own.

Use **seed 42** for every run. This gives **3 runs** in this specification. Set `optimizer.learning_rate` to the run's LR. Do not add or remove learning rates.

| Schedule ID | LR | W&B run name |
|---|---|---|
| `fixed_2048` | 1e-3 | `fixed_2048-warmup_lineardecay_lr-cons_bs-lr_1e-3` |
| `fixed_8192` | 4e-3 | `fixed_8192-warmup_lineardecay_lr-cons_bs-lr_4e-3` |
| `fixed_32768` | 4e-3 | `fixed_32768-warmup_lineardecay_lr-cons_bs-lr_4e-3` |
| `fixed_4096` (reference, not trained) | 4e-3 | `fixed_4096-warmup_lineardecay_lr-cons_bs-lr_4e-3` ([`cbd3c61e`](https://wandb.ai/dynamic_seq_length/Llama3-1B-20B_Fineweb-edu_val-sl-aligned/runs/cbd3c61ecba24c3f835a899f07110e87), finished) |

## Sequence length

Every update `0 <= u < T` of a run uses the run's single length `L`. Keep the same length for all gradient accumulation steps. Stop at `u == T`. Use `seq_len_scheduler.kind = constant` with `seq_len_scheduler.length = L`, as in the reference run.

| Schedule ID | Stage | `start_update` | `end_update` | Updates | Sequence length |
|---|---:|---:|---:|---:|---:|
| `fixed_2048` | 1 | 0 | 38400 | 38400 | 2048 |
| `fixed_8192` | 1 | 0 | 9600 | 9600 | 8192 |
| `fixed_32768` | 1 | 0 | 2400 | 2400 | 32768 |

## Micro-batch size and throughput

**Keep activation checkpointing off** in every run, as in the reference run. Keep the reference parallelism: `D = 8` data-parallel replicas (`parallelism.data_parallel_replicate_degree = 8`, `data_parallel_shard_degree = 1`), no tensor, pipeline, or context parallelism. Keep `D * m * A = 256`, so `m * A = 32`, where `m` is sequences per micro-batch on each GPU and `A` is gradient accumulation steps per optimizer update.

The reference run used `m = 8`, `A = 4` at 4096 (32,768 tokens per GPU micro-batch), with 51,100 tokens per second. Other finished runs of this project used up to 6656 × 8 = 53,248 tokens per GPU micro-batch without running out of memory, with peak reserved memory up to about 98%. Each length uses the largest `m` whose micro-batch stays within that amount:

| Sequence length | Used by | `m` | `A` | Tokens per GPU micro-batch |
|---|---|---:|---:|---:|
| 2048 | `fixed_2048` | 16 | 2 | 32,768 |
| 8192 | `fixed_8192` | 4 | 8 | 32,768 |
| 32768 | `fixed_32768` | 1 | 32 | 32,768 |

1. Use these values directly; do not run a micro-batch search. Peak reserved memory above 90% of the GPU is acceptable, as in the finished runs.
2. Check each length once with a few complete optimizer updates, including optimizer-state allocation and **one validation pass in the reference `length_mode = both`** (at the training length and at 16384). Record peak memory and tokens per second. Only if a length runs out of memory, halve its `m` and report it. If `fixed_32768` does not fit at `m = 1`, stop and report it; do not turn on activation checkpointing or change the parallelism without the user's permission.
3. Write `m` and `A` into the generated config (`microbatch_scheduler.kind = constant`, `microbatch_scheduler.batch_size = m`, and `training.local_batch_size = m`, as in the reference run, where both are 8).
4. Normalize gradients for the full global batch of 256 sequences. Do not apply the accumulation divisor twice. Do not change the global batch size to fit memory.

Keep every other runtime setting exactly as in the reference run, including `dataloader.num_workers`, `pin_memory`, `prefetch_factor`, `compile.enable = false`, `optimizer.implementation`, `metrics.log_freq`, and the parallelism settings. Record the peak memory and tokens per second at each length, the validation time at each length, and the estimated wall-clock time of each run, and report them to the user before starting formal runs.

## Restart

There are no checkpoints, so a stopped run cannot resume. If a run stops, report it to the user. Restart it from update 0 with the same config only when the user asks, and record the lost tokens.

## Run checks

Before training, check for every run:

- The single interval starts at zero and ends at the run's `T`.
- The length is the run's `L` at every update (a multiple of 32, at least 1024, at most 32768).
- Every update uses 256 sequences.
- The token total equals the budget:

```text
T * L * 256 == 20_132_659_200
# 38400 * 2048 * 256 == 9600 * 8192 * 256 == 2400 * 32768 * 256 == 20_132_659_200
```

- The LR rises linearly over the first `W` updates to the run's peak LR and decays linearly to zero at update `T` (table in section "Run settings").
- All 51 validations use the lengths in section "Evaluation and output".

Check the update and token counts during training.

## Evaluation and output

Use the same validation data, token budget, and metrics as the reference run (section "Dataset"). Use `validator.token_intervals = 50` and remove `validator.freq`: evaluate 51 times, once before training, at 49 intermediate token targets (every 402,653,184 tokens), and once after the final update. Evaluate after the update that reaches each target and record the actual count.

Keep `validator.length_mode = both`, as in the reference run: every validation evaluates the training-aligned length and the fixed length 16384, and logs `validation_metrics/loss_aligned` and `validation_metrics/loss_fixed`. The aligned length of a fixed-length run is its training length at every validation.

Keep `validator.token_budget = 15320140` tokens per validation at every length. The reference run cuts each packed 16384 sequence into pieces of the aligned length: at 4096 it evaluates 3744 = 936 * 4 aligned sequences, and 936 sequences at 16384 (the last one partial). Expected counts:

| Schedule ID | Aligned length | Expected aligned sequences | Fixed-length sequences (16384) |
|---|---:|---:|---:|
| `fixed_2048` | 2048 | 7488 (= 936 * 8) | 936 |
| `fixed_4096` (reference) | 4096 | 3744 (observed) | 936 (observed) |
| `fixed_8192` | 8192 | 1872 (= 936 * 2) | 936 |
| `fixed_32768` | 32768 | see below | 936 |

**Validation at 32768.** The packed validation sequences are 16384 long, so aligned sequences of 32768 cannot be cut from them. Find out from the code what `length_mode = both` does when the aligned length is longer than the artifact length (for example joining two consecutive packed sequences into one, about 468 sequences; falling back to 16384; or failing). Before any micro-batch test or formal run, report what the code does to the user, with the config fields and code path, and obtain the user's decision. Do not build a new validation artifact or change shared code without permission.

Before any micro-batch test or formal run, show the user the validation plan of each run: aligned length, number of sequences and evaluated tokens per validation, and the config fields and code path that set them. Record the length, `num_sequences`, `num_sequences_aligned`, and `evaluated_tokens` of every validation.

Validation losses at different aligned lengths are not directly comparable with each other. Compare the runs of the sweep by `validation_metrics/loss_fixed` (16384) and report `loss_aligned` with its length.

### Reproduction check with `fixed_4096`

Before the first formal run, check that the setup on this server reproduces the reference run:

1. Generate the `fixed_4096` config of this specification (`T = 19200`, `L = 4096`, `m = 8`, `A = 4`, LR `4e-3`, warmup 960).
2. Train it for the first 384 updates, up to and including the first intermediate validation target (402,653,184 tokens). Do not log this check to the formal project, and do not keep it as a formal run.
3. Compare with the reference run [`cbd3c61e`](https://wandb.ai/dynamic_seq_length/Llama3-1B-20B_Fineweb-edu_val-sl-aligned/runs/cbd3c61ecba24c3f835a899f07110e87): validations `index = 0` and `index = 1` (`loss_aligned`, `loss_fixed`, `num_sequences`, `num_sequences_aligned`, `evaluated_tokens`) and the training loss of each of the 384 updates.
4. Show the comparison to the user. The losses must agree up to numerical noise. If anything differs, stop and report it before the formal runs.

Produce one configuration for each of the three schedules under `llama3_1b-fixed_sl_sweep-valaligned-warmup5_linear95_lr-constant-bs`, with the selected micro-batch and accumulation values, and a launcher for the 3 runs. Record each run's input settings, batch configuration, update count, token count, validation results (with length), and training time.

Prepare the configurations and hardware tests first. Start full training only when the user requests it.
