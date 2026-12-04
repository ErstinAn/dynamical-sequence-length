---
name: launch-sequence-experiment
description: Generate local training configurations from a sequence schedule specification. Launch the agreed runs on a server that passed the repository smoke test.
---

# Launch a sequence length experiment

Give the agent one experiment file. For example, send this message from the repository root (`dynamic_seq_len/`).

```text
Use @docs/sl_schedule_docs/Dec_3_sl_schedule/optimal_sl_schedule_moe_val_aligned/5stages-constant_lr-constant-bs.md and its linked launch prompt.
Prepare the configurations. Launch the runs that we agreed to submit.
```

Use the named file as the experiment specification. For a new experiment, replace that one file name.
This prompt and its specifications are in `docs/sl_schedule_docs/Dec_3_sl_schedule/optimal_sl_schedule_moe_val_aligned/` (relative to the repository root). Links between them are relative to this folder (for example `[experiment launch prompt](finewebedu_experiment_launch_prompt.md)`). Links to repository guides are relative to this folder too: `../../../codebase_kick_off/` is `docs/codebase_kick_off/`, and `../../../formal_training.md` is `docs/formal_training.md`. If one does not resolve, find the guide by its file name in the repository and report the broken link.
Keep shared experiment changes in Markdown in `docs/sl_schedule_docs/Dec_3_sl_schedule/optimal_sl_schedule_moe_val_aligned/`, next to this prompt.
Generate machine-specific YAML and job files under the ignored directory `local/generated_configs/<experiment>/`.
If the existing code cannot express a requirement, identify the gap and its effect.
Obtain explicit permission before changing shared code.

## 1. Read the specification and the smoke record

Use the checkout and environment from the successful smoke on this server. Take only the software environment, job file, submission command, Slurm settings, shared storage path, and W&B credentials from the smoke; the smoke data and tokenizer play no role here.

**If the specification names a W&B reference run, that run is the authority for the model, initialization, training data, tokenizer, and validation data.** The specification can still change the validation sequence length (section 2).
The `qwen3_a1b-*` MoE specifications take the MoE model from their reference run as well. A model config file in the launch request is optional; if one is given, only compare it with the reference model and report differences, and do not use it to change the model.
Read its config with the W&B API. If the specification gives the run name and project but no run ID, find the run by name in that project; if no finished run or more than one run matches, stop and ask the user. Use its dataset paths and require that both manifest SHA-256 values match it.
If the smoke config uses other data or another tokenizer, ignore them and report the difference.
If the reference data are missing on this server or a hash differs, stop and ask the user.
Do not restore or rebuild the public dataset unless the user asks for it.
Confirm the resolved data with the user as the specification requires before measuring micro-batches or submitting runs.
In the same message, confirm the model: name and flavor from the reference run, total and active parameter counts, and the comparison with a model config file if one was given.

Every specification for this prompt names a W&B reference run. Never take the training data, validation data, or tokenizer from the smoke record or a smoke config. If a specification names no W&B reference run, stop and ask the user for the data source.

Use one node with eight NVIDIA H200 GPUs for each run by default.
Use a different layout only when the user requests it. Check the smoke record for the requested layout.
For the default, verify one hostname and eight ranks in one training group.
If the matching smoke record is missing, follow the [target-server smoke guide](../../../codebase_kick_off/getting_started.md) before submission.

Recover the working job file, submission command, Slurm settings, and shared storage path from that smoke.
Read the W&B reference run and the experiment overrides.
A W&B config is a resolved record; map each field to the repository's YAML format instead of copying object representations.
Read the learning rate (one value or a list of candidates), formal W&B destination, and run naming pattern from the specification.

**Learning-rate option.** A specification gives either one `learning_rate` (run that value) or an `lr_grid`. By default, run every value in the `lr_grid`. If the launch request says not to sweep the learning rate, run one LR per specification instead: `5e-4` for `constant_lr-constant-bs`, and a peak LR of `2e-3` for `warmup5_linear95_lr-constant-bs` and `wsd5_75_20_lr-constant-bs`. This gives one run per sequence-length setting. Keep the run naming pattern, with `{x}` set to that LR. If the request is unclear about this option, ask before generating configs, and state the chosen option and the number of runs in the confirmation message.
Ask for all missing inputs in one message. Keep pending values open during preparation.

## 2. Translate the schedule into launch settings

Create a local schedule template for each schedule in the specification.
Derive optimizer steps, cumulative nominal tokens, validation targets, and checkpoint targets.
Check every stage boundary and the exact total against the specification.

Keep the reference model (including MoE auxiliary losses such as the load-balancing loss), initialization, data order, loss, and optimizer unless the specification explicitly changes them.

Apply these overrides under `fixed` in each formal YAML. Remove the smoke setting `validator.freq` from that YAML.

```yaml
fixed:
  smoke_test: false
  validator.token_intervals: 50
```

Run 51 validations. Evaluate once before training, at 49 intermediate targets, and once after the final update.
Use cumulative nominal training tokens for the targets. Evaluate after the first complete update that reaches each target.
Keep all ten complete checkpoints at 10% increments of the token budget, including the final state.
When the specification lists the update count of each checkpoint, check the generated plan against that table.

**Validation sequence length: follow the specification and confirm it with the user.** Specifications differ here. The dense specifications validate at the fixed length `validator.eval_seq_len = 16384` with the `validation_packed_16384` artifact. A specification that says the validation length follows the training schedule (for example the `qwen3_a1b-5stages-*` MoE specifications) evaluates each validation at the training length of the last completed update; the validation before training uses the length of update 0.
Find out from the code and the generated config which length each validation actually uses, and how `validator.token_budget` tokens of the same validation set are cut into sequences at each length. Check every schedule in the specification; for a staged schedule, also check a validation exactly at a stage boundary.
Report the result in the confirmation message before any micro-batch test or formal run: the length used at the initial validation, at each stage (if the schedule has more than one), and at the final validation, together with the config fields and code path that set it. If the code does not support the rule of the specification, report the gap and obtain permission before changing shared code. Use the same validation rule for every run in the batch.

Use the pinned TorchTitan LR scheduler. For the three LR-schedule specifications below, set `lr_scheduler.decay_type` to `linear`.
Set `optimizer.learning_rate` to the specified LR for that run. Prefix each field below with `lr_scheduler.` in `fixed`.

Match a specification to a row by its LR-schedule name, ignoring a prefix such as `qwen3_a1b-5stages-`.

| Specification | `warmup_steps` | `decay_ratio` | `min_lr_factor` |
|---|---:|---:|---:|
| `constant_lr-constant-bs` | 0 | Omit | 1.0 |
| `warmup5_linear95_lr-constant-bs` | 5% of optimizer updates | 0.95 | 0.0 |
| `wsd5_75_20_lr-constant-bs` | 5% of optimizer updates | 0.20 | 0.0 |

Compute 5% warmup from each run's own update count. For example, write 960 for 19,200 updates, 240 for 4,800, 1,920 for 38,400, and 7,358 for 147,160.
Use the warmup and decay counts in the specification's run table when it gives them.
Use TorchTitan's native behavior at each phase boundary. Both decay schedules reach zero after the final optimizer update.

For each decay schedule, check the first update, peak LR, first decrease, and final update.
For constant LR, check that every update uses the candidate LR.
Record the LR after the final update separately.
If the specification and scheduler differ, report the first difference before changing either one.

## 3. Measure microbatches and check each config

If the specification requires new measurements for a different model (for example the MoE specifications), measure every length it lists, even when it gives dense starting values, and follow its micro-batch and memory search: the memory settings it lists (for example FSDP or activation checkpointing), the micro-batch candidates, and its selection rule. Where the specification selects for the highest throughput, follow it rather than stopping at the first setting that fits. Keep one memory setting for the whole run.
Otherwise, if the specification gives micro-batch values from its reference run, start from those values and follow its tests and activation-checkpointing setting.
If the specification gives neither, reuse matching measurements from the target server. Measure missing settings with complete optimizer updates.
Check peak memory and tokens per second at the requested GPU count.
Check that data-parallel ranks × microbatch × accumulation equals the specified global batch at every stage (at every update for a single-length run).

Generate one runnable YAML for each approved schedule, LR, and seed combination.
Copy the top-level `num_gpus: 8` from the smoke config for the default allocation.
Copy the specified project name to `wandb.project`. Set `wandb.entity` to the team confirmed for the formal runs.
Set the top-level YAML field `name` from the specification's `wandb_run_name` template.
Substitute only its placeholders. Preserve the spelling, case, and punctuation in the resulting name.

Formal training requires online W&B. Load the approved credentials as in smoke. [W&B credential setup](../../../codebase_kick_off/getting_started.md#verify-wb-access)
Set `ENTITY` and `PROJECT` to the formal values from the generated YAML.
Run this check before submission and once inside each allocation before starting workers.

```bash
python scripts/check_wandb_access.py "$ENTITY" "$PROJECT"
```

Require `W&B login OK` for that exact destination. If the check fails, stop and follow the linked credential setup.
Keep the specified project and run names.

From the repository root, run this command for each generated YAML.
Set `CONFIG` to the YAML path. The default allocation uses eight GPUs.

```bash
python scripts/train.py "$CONFIG" --nproc 8 --dry-run
```

Compare the printed token plan with the specification.
For token-based validation, check the initial point, the final point, and all intermediate targets.
Estimate run time and storage from the measured settings and the number of runs.

## 4. Submit the agreed runs

Run the checked command inside the smoke job allocation layout. Remove `--dry-run` to start training.
Start one driver on the host with access to all eight GPUs.
The dry run above checks the plan. Use the matching smoke job file for distributed execution.
Check the site's current submission limits. Use shared storage for logs and checkpoints.

Read the optional `max_concurrent_runs` from the specification or the user's launch request.
Omit it or set it to `null` for no user limit. A positive integer limits runs with active GPU allocations.
Count all schedules, LRs, seeds, and retries in this batch together. Exclude pending jobs from this count.

Apply the limit in Slurm. For example, ten runs with a limit of two fit one array with `--array=0-9%2`.
If the batch needs separate submissions, enforce one limit across them. Account for active jobs before submitting retries.
Site limits on running and submitted jobs apply in both cases. [Slurm job arrays](https://slurm.schedmd.com/job_array.html)

Submit the requested combinations within the agreed resource budget.
If the request covers preparation only, report the dry run and the exact submission command.

## 5. Verify launch and recovery

Record the code revision, config path, job ID, run directory, and W&B link for each submitted run.
Check the first training loss and the first scheduled validation against the actual training token count.
For a token-based baseline, check validation at zero tokens before the first update.
Check that the sequence length of each validation follows the specification's validation-length rule, at the first validation and, for a staged schedule, at the first validation after each stage change.

If a run stops, check its job state and latest complete checkpoint.
For recovery, reuse the node layout, replica count, and environment from the original run.
Use the recovery command verified during smoke with the original run directory.

At completion, check the final token count, validation records, checkpoint count, and scheduler exit status.
Report which runs finished and which still need attention. See the [formal run guide](../../../formal_training.md) for launch and recovery details.
