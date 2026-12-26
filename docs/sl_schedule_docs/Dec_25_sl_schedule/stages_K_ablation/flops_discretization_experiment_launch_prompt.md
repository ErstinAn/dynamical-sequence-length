---
name: launch-flops-discretization-ablation
description: Prepare, launch, monitor, recover and verify six fixed-batch sequence length experiments on the original training server.
---

# Run the six sequence length experiments

Use the training server and working checkout that ran the two 5-stage references. Read both linked specifications. **Launch exactly six experiments and follow them through final verification.** Each row below covers three independent runs. The reference runs are already complete.

| Specification | Peak LR | New stage counts | New runs | Completed 5-stage W&B reference |
|---|---:|---|---:|---|
| [Llama3-1B · Dense](dense_minmax_staged_3_10_20-warmup5_linear95_lr-constant-bs.md) | 2e-3 | 3, 10, 20 | 3 | [`66dd16cfeee445708ee9fce358db48fa`](https://wandb.ai/dynamic_seq_length/FLOPS_Llama3-1B-20B_Fineweb-edu_val-sl-aligned/runs/66dd16cfeee445708ee9fce358db48fa) |
| [QWEN3-A1B · MoE](moe_minmax_staged_3_10_20-warmup5_linear95_lr-constant-bs.md) | 4e-3 | 3, 10, 20 | 3 | [`31a5916faec14b6ab0c41849505cd1ba`](https://wandb.ai/dynamic_seq_length/FLOPS_QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned/runs/31a5916faec14b6ab0c41849505cd1ba) |

The only experimental variable is the sequence length schedule. Use the given schedules directly. Preserve the original training and logging behavior. Do not repeat K=5, add learning rates, introduce metrics or analyze the results.

Proceed through routine checks, submission, monitoring and recovery without waiting for another confirmation. If the operator explicitly requests a subset or a dry run only, honor that scope. Escalate only unresolved blockers that need access, a change to an approved setting or a decision about an ambiguous existing run. Continue all independent work.

## 1. Preserve the server checkout and recover the references

- Treat the three Markdown files as the complete launch instructions. Read them from a separate directory. Keep the server's existing source, branch, local changes, environment and job templates intact. Do not pull, merge, rebase, switch branches, reset the checkout or install the schedule solver.
- Locate the saved YAML, launch command, environment, storage roots and job template for each reference. Read `wandb.Api().run("dynamic_seq_length/<project>/<run_id>")` with the project and ID from the corresponding specification. Check the run name, `state == "finished"`, 19,200 completed updates, fixed batch 256, peak LR and `progress_mode == "flops"`. The recorded revision identifies the original training code. Keep using the compatible server implementation.
- Use the saved YAML as the base and compare the resolved configuration with `run.config`. If the YAML is unavailable, reconstruct it using the server's established launcher format and the resolved fields. W&B function and sharding representations are unsuitable as literal YAML. Keep credentials in the existing secure environment.
- Verify both manifest hashes, the training split and order, stream packing, tokenizer, validation artifact and model configuration against the reference. Resolve path aliases only when they point to the same verified assets. Do not regenerate the data or initialize from the reference checkpoint.

## 2. Track the six runs and prevent duplicate submissions

Keep a persistent local status file in the server's private experiment directory. Record one entry per model and K with the exact project and run name, reference ID, code revision, config path, output directory, job IDs, W&B links, latest complete checkpoint and verification status. Update it after every submission, restart or status change. Use this file to resume supervision if interrupted.

Before each submission or retry, check that file, scheduler queue and accounting, output directories and W&B. Match the project, name and resolved configuration, including seed, LR, boundaries and lengths. A queued job may have no W&B record yet.

| Existing state | Action |
|---|---|
| No matching attempt | Prepare one fresh run with a unique ID and output directory. |
| Queued or running | Monitor the existing job. |
| Completed | Verify the artifacts and W&B history before marking it complete. |
| Interrupted with a complete checkpoint | Confirm the prior workers have exited, diagnose the cause and use the recovery procedure below. |
| Conflicting configuration or ambiguous ownership | Preserve existing files and jobs. Flag that combination and proceed with the others. |

## 3. Generate and check each configuration

1. Copy the matching reference configuration. Merge the six fields from the chosen K's YAML block into its existing `fixed` mapping. Preserve all other keys. The six fields specify the length boundaries and lengths, exact FLOPs budget, initial local batch, microbatch anchor steps and microbatch sizes.
2. Use the exact new run name, W&B entity and project from the specification. Use separate model and schedule directories. Keep generated YAML and launch scripts under an ignored local directory such as `local/generated_configs/dec25/<model>/<K>/`. Compare resolved fields against the reference. Apart from those six fields, only run identity and output paths should change.
3. Use the server's existing preflight commands. With the original launcher, set `CONFIG` to the generated YAML, `ENTITY=dynamic_seq_length` and `PROJECT` to the corresponding FLOPs project, then run

```bash
python scripts/check_wandb_access.py "$ENTITY" "$PROJECT"
python scripts/train.py "$CONFIG" --nproc 8 --dry-run
```

Use equivalent server commands if the local wrapper differs. Require online W&B access for the correct project and verify it again inside the allocation. Check the following against the resolved plan for each run.

- **Training.** Use 19,200 updates, 960 warmup steps, 0.95 linear decay, seed 42 and 256 sequences per update. Check every update against the stage table. At boundary b, one-based step b still uses the preceding stage and step b+1 uses the next. Require `8 × m × A = 256` throughout.
- **Budget.** Use integer arithmetic. Sum `256 × (c1 × s + c2 × s²)` over all updates. The result must equal the selected `flops_budget` B. The cumulative value at step 19,199 must be smaller. Large values read from W&B may be rounded. Use the exact integers in the specification and the local plan. Keep training `token_budget = 0` and `validator.token_budget = 15320140`.
- **Validation and saving.** Compare all 51 validation steps and all ten checkpoint steps with the specification. For validation indices 0 through 50 use `(i*B+49)//50`. For checkpoint indices 1 through 10 use `(j*B+9)//10`. Each target fires at the first completed update that reaches it. Keep `validator.token_intervals = 50` and `validator.length_mode = both`. Fixed validation uses 16,384. Aligned validation uses the most recent completed update's length, or the first length at initialization. Some short stages contain no validation point.
- **Resources.** Use the original one-node, eight-H200 layout with replicated data parallelism. Check current site limits, the existing allocation and storage for ten full checkpoints per run. Follow the server's established memory checks for new length and microbatch combinations, including optimizer state and both validation lengths. Keep tests out of the formal projects. A reproducible out-of-memory failure requires reporting the affected combination before changing its settings.

## 4. Submit, monitor and recover

Use the successful server job template, scheduler account and resource settings, subject to current site and operator limits. Use the server's existing concurrency policy across all six runs and retries. If capacity is limited, queue or stagger the remaining runs automatically. Start one driver on each allocated node with eight local workers. With the original launcher the in-allocation command is

```bash
python scripts/train.py "$CONFIG" --nproc 8
```

Record each job ID immediately. Use scheduler-aware waits and check periodically through queueing and training. Confirm the initial validation, first finite training loss, stage changes and first complete checkpoint. Send brief updates at meaningful milestones and report blockers promptly. A successful dry run, a job ID or the first loss is an intermediate result.

If a job stops, inspect its exit state, logs, latest checkpoint and remaining allocation. Correct recoverable infrastructure issues within the existing settings. Use the original server's verified resume command and the latest complete checkpoint **from that same experiment**. Preserve the run directory, config, data position, code and parallel layout. Confirm cumulative progress, next LR, length and microbatch after recovery. Track all attempts and their W&B IDs. If a transient failure occurred before the first checkpoint, retry from the original initialization only after ruling out a live attempt and preserving the failed logs. Avoid repeated retries of the same deterministic failure. Never silently change the experimental settings.

## 5. Verify completion and report

For each experiment verify the scheduler exit state, completed update 19,200, exact local FLOPs and nominal token totals, and ten complete checkpoints including the final one. Check the original training logs and W&B history for all validation indices 0–50 with both `validation_metrics/loss_fixed` and `validation_metrics/loss_aligned` at the specified steps. Use unsampled history, account for restarts and re-read after a delay if W&B is still syncing. Investigate unresolved gaps against local validation records before declaring anything missing.

Return one compact table with model, K, LR, job IDs, final status, completed step, checkpoint and validation counts, output directory and W&B links. Include any unresolved blockers and recovery actions. Leave scientific comparisons to the researcher.
