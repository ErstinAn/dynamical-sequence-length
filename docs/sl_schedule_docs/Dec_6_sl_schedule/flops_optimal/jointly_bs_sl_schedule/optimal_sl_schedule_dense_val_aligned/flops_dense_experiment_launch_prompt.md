---
name: launch-flops-joint-batch-sequence-experiment
description: Generate local training configurations from a sequence schedule specification. Launch the agreed runs on a server that passed the repository smoke test.
---

# Launch a FLOPs-budget joint batch size and sequence length experiment

Give the agent one experiment file. For example, send this message from the repository root (`dynamic_seq_len/`).

```text
Use @"docs/sl_schedule_docs/Dec_6_sl_schedule/flops_optimal/jointly_bs_sl_schedule/optimal_sl_schedule_dense_val_aligned/jointly_minmax_staged_5-constant_lr.md" and its linked launch prompt.
Prepare the configurations. Launch the runs that we agreed to submit.
```

Use the named file as the experiment specification. For a new experiment, replace that one file name.
This prompt and its specifications are in `docs/sl_schedule_docs/Dec_6_sl_schedule/flops_optimal/jointly_bs_sl_schedule/optimal_sl_schedule_dense_val_aligned/` (relative to the repository root). Links between them are relative to this folder (for example `[experiment launch prompt](flops_dense_experiment_launch_prompt.md)`). Links to repository guides are relative to this folder too: `../../../../../codebase_kick_off/` is `docs/codebase_kick_off/`, and `../../../../../formal_training.md` is `docs/formal_training.md`. If one does not resolve, find the guide by its file name in the repository and report the broken link.
Keep shared experiment changes in Markdown in `docs/sl_schedule_docs/Dec_6_sl_schedule/flops_optimal/jointly_bs_sl_schedule/optimal_sl_schedule_dense_val_aligned/`, next to this prompt.
Generate machine-specific YAML and job files under the ignored directory `local/generated_configs/<experiment>/`.
If the existing code cannot express a requirement, identify the gap and its effect.
Obtain explicit permission before changing shared code.

## 0. FLOPs progress mode (read first)

**Every run in this batch is a FLOPs-budget run. Each run must be launched in FLOPs mode with its two integer FLOP coefficients `c1` and `c2`; a run without them, or in tokens mode, is invalid. The only exception is the short tokens-mode reproduction check of the reference run, which each specification describes and which is not logged to a formal project.**

The repository's progress code counts training progress with a cumulative measure that is either nominal tokens or nominal FLOPs (`progress_mode = tokens | flops`, as in `token_progress.py`). One update with global batch `b` and length `s` adds `b * s` tokens, or `b * (c1 * s + c2 * s**2)` FLOPs. Tokens mode is the special case `c1 = 1`, `c2 = 0`, and FLOPs mode requires `c2 > 0`. In FLOPs mode the budget (`flops_budget`), the end of training (the first complete update that reaches the budget), the 10% checkpoint targets, and the validation intervals all use the FLOPs measure.

- Copy `progress_mode: flops`, `flops_c1`, `flops_c2`, and `flops_budget` from the specification into every formal YAML, at the config path the progress code reads. Write the integers exactly; do not round `flops_budget` or replace `c1`, `c2` with W&B `tflops`/MFU values.
- The two models have different coefficients (Llama3-1B: `7414710272`, `229376`; QWEN3-A1B: `2071871360`, `151424`). Check that each YAML carries the coefficients of its own model.
- The reference runs ran in tokens mode. Switching to FLOPs mode is a required change, not a difference to report back as an error.
- In each dry run, show the plan's `progress_mode`, `flops_c1`, `flops_c2`, `flops_budget`, `steps`, and the validation (and checkpoint) updates, and compare them with the specification's tables.
- If the code has no FLOPs mode, or a field cannot be set, stop and report it before generating configs. Do not emulate FLOPs mode with a token budget; obtain permission before changing shared code.

## 0b. Global batch schedule (read first)

**Every specification for this prompt changes the global batch size between stages (`jointly_minmax_staged_5`), and the batch is not monotone.** This is the first batch of joint batch + length runs; nothing about the variable batch is verified by earlier formal runs.

- `DynamicSeqBSTrainer` takes the global batch of each update from `batch_size_scheduler`, independently of `seq_len_scheduler`; `_set_batch_step` recomputes the gradient accumulation `global_batch // (dp * microbatch)` at every update, and the dataloader gets `set_batch_shape(seq_len, microbatch_size)` at every update. Before generating configs, read these code paths and verify batch, length and accumulation on both sides of each boundary as described in the formal run guide. Report the result.
- The trainer requires: every update's global batch divisible by `dp * microbatch`; `training.global_batch_size` equal to the batch of the first update; `training.local_batch_size` equal to the micro-batch of the first update. For `kind = increasing`, batches and boundaries must be strictly increasing, and a boundary `b` means that step `b` still uses the old value and step `b + 1` (counted from 1) the new one.
- The batch schedules of this batch are not strictly increasing, so encode them with `batch_size_scheduler.kind = piecewise_linear` and `anchor_steps`, one anchor pair at each stage boundary (the value jumps between two adjacent steps and is never interpolated), as the reference runs encode `microbatch_scheduler`. This use has not been verified: build the batch, length, and micro-batch schedules with `build()` and print every update before any test; compare all 19200 updates with the specification's tables and show the user the values around each boundary.
- The FLOPs progress must add `b * C(s)` with the batch `b` of each update. Gradients are normalized for the global batch of the current update. The LR follows the update index and is not rescaled with the batch.
- If any of these does not hold, stop and report it before generating configs; obtain permission before changing shared code.

## 1. Read the specification and the smoke record

Use the checkout and environment from the successful smoke on this server. Take only the software environment, job file, submission command, Slurm settings, shared storage path, and W&B credentials from the smoke; the smoke data and tokenizer play no role here.

**The W&B reference run of the specification is the authority for the model, initialization, training data, tokenizer, validation data, optimizer, and precision.** The specification changes only the validation sequence length (section 2) and the settings it lists.
Read its config with the W&B API. Use its dataset paths and require that both manifest SHA-256 values match it.
If the smoke config uses other data or another tokenizer, ignore them and report the difference.
If the reference data are missing on this server or a hash differs, stop and ask the user.
Do not restore or rebuild the public dataset unless the user asks for it.
Confirm the resolved data with the user as the specification requires before measuring micro-batches or submitting runs.

Every specification for this prompt names a W&B reference run. Never take the training data, validation data, or tokenizer from the smoke record or a smoke config. If a specification names no W&B reference run, stop and ask the user for the data source.

Use one node with eight NVIDIA H200 GPUs for each run by default.
Use a different layout only when the user requests it. Check the smoke record for the requested layout.
For the default, verify one hostname and eight ranks in one training group.
If the matching smoke record is missing, follow the [target-server smoke guide](../../../../../codebase_kick_off/getting_started.md) before submission.

Recover the working job file, submission command, Slurm settings, and shared storage path from that smoke.
Read the W&B reference run and the experiment overrides.
A W&B config is a resolved record; map each field to the repository's YAML format instead of copying object representations.
Read the learning rate (one value or a list of candidates), formal W&B destination, and run naming pattern from the specification.

**Learning rate.** Every specification gives an `lr_grid`; run every value in it. Each `jointly_minmax_staged_5` specification uses the same grid as the fixed-batch `minmax_staged_5` and `fixed_16384` specifications of its LR schedule (in `../../fixed_bs_sl_schedule/`), so that the three are compared at equal LRs. Set `{x}` in the run name to the run's LR. State the number of runs in the confirmation message.
Ask for all missing inputs in one message. Keep pending values open during preparation.

## 2. Translate the schedule into launch settings

Create a local schedule template for each schedule in the specification.
Derive optimizer steps, cumulative FLOPs (and cumulative nominal tokens as a secondary record), and validation targets.
Check every stage boundary and the exact total against the specification.

Keep the reference model, initialization, data order, loss, and optimizer unless the specification explicitly changes them.

Apply these overrides under `fixed` in each formal YAML. Remove the smoke setting `validator.freq` from that YAML.

```yaml
fixed:
  smoke_test: false
  validator.token_intervals: 50
```

Run 51 validations. Evaluate once before training, at 49 intermediate targets, and once after the final update.
Use cumulative FLOPs for the targets: the 50 intervals of `validator.token_intervals` divide `flops_budget` in FLOPs mode. Evaluate after the first complete update that reaches each target.
**Save checkpoints in every run of this batch.** Keep all ten complete checkpoints at 10% increments of `flops_budget`, including the final state, as each specification's section "Model initialization and model checkpoints" describes (`checkpoint.enable = true`). The reference runs saved no checkpoint; saving them is a required change, not a difference to report as an error. Check the generated plan against the specification's checkpoint table, and check in the first saved checkpoint that it is complete.

**Validation sequence length: it follows the training schedule. Confirm it with the user.** This is the difference from the earlier dense experiments, which validated at the fixed length `validator.eval_seq_len = 16384` with the `validation_packed_16384` artifact. Every specification for this prompt evaluates each validation at the training length of the last completed update; the validation before training uses the length of update 0. Every specification for this prompt keeps `validator.length_mode = both`, so each validation also evaluates the fixed length 16384. The validation batch (`validator.token_budget`, `validator.eval_local_batch_size`) does not change with the training batch. If a training length is longer than the packed validation sequences (16384), follow the specification and ask the user before choosing how to validate it.
Find out from the code and the generated config which length each validation actually uses, and how `validator.token_budget` tokens of the same validation set are cut into sequences at each length. Check every schedule in the specification; for a staged schedule, also check a validation exactly at a stage boundary.
Report the result in the confirmation message before any micro-batch test or formal run: the length used at the initial validation, at each stage (if the schedule has more than one), and at the final validation, together with the config fields and code path that set it. If the code does not support the rule of the specification, report the gap and obtain permission before changing shared code. Use the same validation rule for every run in the batch.

Use the pinned TorchTitan LR scheduler. For the three LR-schedule specifications below, set `lr_scheduler.decay_type` to `linear`.
Set `optimizer.learning_rate` to the specified LR for that run. Prefix each field below with `lr_scheduler.` in `fixed`.

Match a specification to a row by its LR-schedule name, ignoring the prefix `llama3_1b-flops-jointly_minmax_staged_5-`.

| Specification | `warmup_steps` | `decay_ratio` | `min_lr_factor` |
|---|---:|---:|---:|
| `constant_lr` | 0 | Omit | 1.0 |
| `warmup5_linear95_lr` | 5% of optimizer updates | 0.95 | 0.0 |
| `wsd5_75_20_lr` | 5% of optimizer updates | 0.20 | 0.0 |

Compute 5% warmup from each run's own update count, rounded to the nearest integer. Every run in this batch has 19,200 updates, so `warmup_steps = 960`; the counts do not depend on the batch size.
Use the warmup and decay counts in the specification's run table when it gives them.
Use TorchTitan's native behavior at each phase boundary. Both decay schedules reach zero after the final optimizer update.

For each decay schedule, check the first update, peak LR, first decrease, and final update.
For constant LR, check that every update uses the candidate LR.
Record the LR after the final update separately.
If the specification and scheduler differ, report the first difference before changing either one.

## 3. Measure microbatches and check each config

Use the micro-batch values that the specification gives; they follow the token-per-GPU memory limit of the finished runs of the project, and no micro-batch search is needed. Keep the reference parallelism (pure data parallelism, no FSDP, no activation checkpointing). Check each stage once (its length, micro-batch, and accumulation) with a few complete optimizer updates and one validation pass, because validation runs at the training length; peak reserved memory above 90% is acceptable. Some micro-batches are not powers of 2; the specification gives a power-of-2 fallback for each stage. Only if a stage runs out of memory or fails with its micro-batch, use the fallback and report it.
Check peak memory and tokens per second at the requested GPU count.
Check that data-parallel ranks × microbatch × accumulation equals the global batch of the stage at every update; the global batch changes between stages.

Generate one runnable YAML for each approved schedule, LR, and seed combination.
Copy the top-level `num_gpus: 8` from the smoke config for the default allocation.
Copy the specified project name to `wandb.project`. Set `wandb.entity` to the team confirmed for the formal runs.
Set the top-level YAML field `name` from the specification's `wandb_run_name` template.
Substitute only its placeholders. Preserve the spelling, case, and punctuation in the resulting name.

Formal training requires online W&B. Load the approved credentials as in smoke. [W&B credential setup](../../../../../codebase_kick_off/getting_started.md#verify-wb-access)
Set `ENTITY` and `PROJECT` to the formal values from the generated YAML.
Run this check before submission and once inside each allocation before starting workers.

```bash
python scripts/check_wandb_access.py "$ENTITY" "$PROJECT"
```

Require `W&B login OK` for that exact destination. If the check fails, stop and follow the linked credential setup. The formal projects of this batch (`FLOPS_Llama3-1B-20B_Fineweb-edu_val-sl-aligned`, `FLOPS_QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned`) also hold the fixed-batch FLOPs runs and may not exist yet; the first FLOPs run creates each one. If the check fails only because the project does not exist yet, report it and ask the user before creating the project.
Keep the specified project and run names.

From the repository root, run this command for each generated YAML.
Set `CONFIG` to the YAML path. The default allocation uses eight GPUs.

```bash
python scripts/train.py "$CONFIG" --nproc 8 --dry-run
```

Compare the printed FLOPs plan (`progress_mode`, `flops_c1`, `flops_c2`, `flops_budget`, `steps`) and the per-update global batch, length, and micro-batch with the specification.
Before the first formal run, complete the specification's reproduction check and show the comparison to the user.
For FLOPs-based validation, check the initial point, the final point, and all intermediate targets against the validation updates listed in the specification.
Estimate run time and storage from the measured settings and the number of runs.

## 4. Submit the agreed runs

Run the checked command inside the smoke job allocation layout. Remove `--dry-run` to start training.
Start one driver on the host with access to all eight GPUs.
The dry run above checks the plan. Use the matching smoke job file for distributed execution.
Check the site's current submission limits. Use shared storage for logs.

Read the optional `max_concurrent_runs` from the specification or the user's launch request.
Omit it or set it to `null` for no user limit. A positive integer limits runs with active GPU allocations.
Count all schedules, LRs, seeds, and retries in this batch together. Exclude pending jobs from this count.

Apply the limit in Slurm. For example, ten runs with a limit of two fit one array with `--array=0-9%2`.
If the batch needs separate submissions, enforce one limit across them. Account for active jobs before submitting retries.
Site limits on running and submitted jobs apply in both cases. [Slurm job arrays](https://slurm.schedmd.com/job_array.html)

Submit the requested combinations within the agreed resource budget.
If the request covers preparation only, report the dry run and the exact submission command.

## 5. Verify launch and completion

Record the code revision, config path, job ID, run directory, and W&B link for each submitted run.
Check the first training loss and the first scheduled validation against the actual training token count.
Check the validation at zero FLOPs before the first update.
Check that the sequence length of each validation follows the specification's validation-length rule, at the first validation and, for a staged schedule, at the first validation after each stage change.

If a run stops, check its job state, log, and latest complete checkpoint, and report it to the user. Resume it from that checkpoint with the recovery command verified during smoke, the original run directory, and the same config, node layout, replica count, and environment. Record retries and their extra FLOPs and tokens.

At completion, check the final FLOPs (equal to `flops_budget`), token count, and the logged global batch of each stage, the 51 validation records, and scheduler exit status.
Report which runs finished and which still need attention. See the [formal run guide](../../../../../formal_training.md) for launch details.
