---
name: launch-flops-fixed-tokens-per-step
description: Run and verify the six fixed-token schedules on the server that produced the tagged minimax references.
---

# Launch six fixed-token experiments

Read the [Dense settings](dense_fixed_tokens_per_step.md), [MoE settings](moe_fixed_tokens_per_step.md) and [machine-readable schedules](fixed_token_schedules.json). Preserve the server checkout, local changes, job templates and environment. No repository update or solver installation is needed.

Launch one run for each model and LR curve using the matching W&B reference in its model specification. When used alone, this prompt covers only the six fixed-token runs. When following the [12-run campaign](../launch_all_12.md), apply these instructions to its six fixed-token rows and use the shared queue. The references are complete. Do not repeat them, add LR points, change metrics or analyze results.

| Model | Constant LR | Warmup + linear decay | Warmup + stable + decay |
|---|---:|---:|---:|
| Llama3-1B | 5e-4 | 2e-3 | 2e-3 |
| QWEN3-A1B | 1e-3 | 4e-3 | 4e-3 |

Follow each experiment through final verification. Respect any narrower scope from the operator. Handle routine decisions autonomously and continue independent runs when one is blocked. Ask for help only when access is missing, ownership is ambiguous or the resolution would change an experiment setting.

All six plans use the exact discrete solver and have five stages. Check the constant LR plans carefully. Earlier drafts started at length 2,048. The current plans start at 1,024 and switch to 2,048 on step 941. Check any existing configuration against the full schedule before reusing it.

## 1. Recover the matching configuration

For each entry in `runs` in the JSON, retrieve the reference using its exact ID.

```python
import json
from pathlib import Path
import wandb

plans = json.loads(Path("fixed_token_schedules.json").read_text())
assert plans["stage_solver"] == "exact_discrete" and len(plans["runs"]) == 6
api = wandb.Api()
for plan in plans["runs"]:
    assert plan["tags"] == ["baseline"]
    assert [row["seq_len"] for row in plan["stages"]] == [1024, 2048, 4096, 8192, 16384]
    if plan["lr_shape"] == "cons":
        assert plan["fixed"]["seq_len_scheduler.boundaries"] == [940, 12404, 16479, 17342]
    ref = api.run(plan["project_path"] + "/" + plan["reference"]["run_id"])
    assert ref.state == "finished" and ref.name == plan["reference"]["name"]
    assert ref.summary["validation_metrics/completed_updates"] == plans["steps"]
    assert ref.config["optimizer"]["learning_rate"] == plan["peak_lr"]
    assert ref.config["lr_scheduler"] == plan["lr_scheduler"]
    assert ref.config["batch_size_scheduler"]["kind"] == "constant"
    assert ref.config["training"]["global_batch_size"] == 256
    assert ref.config["progress_mode"] == plans["progress_mode"]
    assert (ref.config["flops_c1"], ref.config["flops_c2"]) == (plan["flops_c1"], plan["flops_c2"])
```

Find that run's original YAML, command, asset roots and job template. Use the server's existing compatible training code. Recover the single resolved LR point even if the original YAML contained a sweep. Compare the resolved config with W&B. If needed, rebuild it in the server's launcher format, preserving all resolved values. W&B function and sharding representations are unsuitable for literal YAML. Verify both manifest hashes, stream packing, tokenizer, splits, data order and validation artifact. Preserve the random initialization and seed. Never initialize from a baseline checkpoint.

## 2. Prepare one job per matched pair

- Create a private working directory and persistent status file keyed by project and new run name. Record the reference ID, source revision, resolved YAML, output directory, job IDs, W&B URLs, latest complete checkpoint and verification state. Refresh it after each transition.
- Before submission or retry, reconcile the status file with scheduler queue and accounting, output folders and W&B. Queued jobs can lack a W&B record. Adopt and monitor any matching live job. Verify any finished run. Preserve conflicting attempts and flag them.
- Copy the matched configuration. Merge only `plan["fixed"]` into the original dotted-key `fixed` mapping, removing duplicate overrides from any sweep or command line. Keep the reference entity and project. Set `plan["run_name"]`, a fresh ID and an isolated output directory.
- Use `plan["tags"]` as the complete W&B tag list for each new run. Keep only `baseline`. Remove any inherited `minmax_schedule` tag from the launch settings. Leave the completed references unchanged.
- Check the resolved diff against the matching reference. Only the listed schedule fields, exact stopping budget, run identity, W&B tags and output paths may differ. Preserve LR, seed, precision, optimizer, parallelism, data, validation policy, logging and checkpoint policy. The original LR curve follows the optimizer update index throughout.

## 3. Check the plan before submission

Use the server's standard preflight commands. With the original wrapper, set `CONFIG` to the new YAML and `PROJECT` to the project name without the entity.

```bash
python scripts/check_wandb_access.py dynamic_seq_length "$PROJECT"
python scripts/train.py "$CONFIG" --nproc 8 --dry-run
```

Require all of the following in the resolved plan.

1. All 19,200 updates match the JSON stage rows. A row covers one-based training steps `start + 1` through `end`. At every step require `batch × seq_len = 1048576` and `8 × microbatch × accumulation = batch`. Confirm both sides of each boundary, including changes in data loading. Check the initial global and local batches against step 1.
2. Compute FLOPs using integer arithmetic and the scheduled batch of each update. The total must equal `plan["fixed"]["flops_budget"]` at update 19,200 and stay below it through update 19,199. The nominal token total must equal 20,132,659,200. Preserve FLOPs progress and training `token_budget = 0`. Large W&B numbers can be rounded.
3. Check all ten `checkpoint_steps` and all 51 `validation_steps` against the JSON. Validation uses both fixed length 16,384 and the most recent training length, with the first length at initialization.
4. Use the original eight-replica layout. Verify memory for each distinct length and microbatch pair, including the optimizer and both validation lengths. Check storage for ten full checkpoints per run. Keep any tests outside formal projects.

## 4. Submit and monitor to completion

Use the server's established scheduler, allocation, job template and concurrency policy. Queue or stagger the six jobs automatically as capacity allows. Verify online W&B access inside each allocation. Run one driver with eight local workers. With the original launcher, use `WANDB_TAGS=baseline python scripts/train.py "$CONFIG" --nproc 8`. Set the same tag on every restart. Record job IDs immediately. Once each new W&B run appears, verify that its only tag is `baseline`.

Monitor queueing, startup, initial validation, finite training loss, stage transitions, checkpoint writes and termination. Check for a live attempt before any retry. Diagnose failures from scheduler state and logs. Correct transient infrastructure problems within the approved settings. Resume only from the latest complete checkpoint of that same experiment, using the recorded directory, configuration, process layout and server recovery command. Verify restored data position, step, FLOPs, LR, length and batch. If interrupted before the first checkpoint, preserve logs and restart from initialization once the prior attempt has exited. Avoid retry loops on deterministic errors.

Verify successful job completion, update 19,200, exact local totals and ten full checkpoints including the final one. Read unsampled W&B history across attempts and check indices 0–50 at the specified updates with both `validation_metrics/loss_fixed` and `validation_metrics/loss_aligned`. If syncing lags, wait and read again before reporting gaps. Reconcile against local logs. Report one compact table with model, LR curve, peak LR, job IDs, status, completed steps, checkpoint and validation counts, output path and W&B URLs. Include any blockers or recoveries.
