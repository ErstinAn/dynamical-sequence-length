# Launch and verify all 12 Dec 25 experiments

Run this campaign on the server that produced the W&B references. **Complete exactly 12 logical runs** across both folders. Use one submission queue, one persistent status file and the server's usual concurrency limit across all attempts. Proceed through preflight, submission, monitoring, recovery and final verification without routine approval pauses.

| Model | Fixed batch 256 · linear decay | Fixed tokens per update · K = 5 | Total |
|---|---|---|---:|
| Llama3-1B | [K = 3, 10, 20](stages_K_ablation/dense_minmax_staged_3_10_20-warmup5_linear95_lr-constant-bs.md) at 2e-3 | [Constant 5e-4, linear 2e-3, WSD 2e-3](perstep_fixed_schedule/dense_fixed_tokens_per_step.md) | 6 |
| QWEN3-A1B | [K = 3, 10, 20](stages_K_ablation/moe_minmax_staged_3_10_20-warmup5_linear95_lr-constant-bs.md) at 4e-3 | [Constant 1e-3, linear 4e-3, WSD 4e-3](perstep_fixed_schedule/moe_fixed_tokens_per_step.md) | 6 |

This file defines the full scope. Apply the [fixed-batch instructions](stages_K_ablation/flops_discretization_experiment_launch_prompt.md) and [fixed-token instructions](perstep_fixed_schedule/flops_fixed_tokens_experiment_launch_prompt.md) to their respective six rows only. Each standalone prompt describes half of this campaign. Do not start separate launchers for those prompts. The six completed K = 5 **fixed-batch** references supply configurations only. All six K = 5 **fixed-token** rows belong in the queue. Exclude older campaigns, additional stage counts, LR sweeps and new metrics.

## Build the queue from the downloaded documents

Keep the downloaded `docs/sl_schedule_docs/` tree separate from the training checkout. Record its source commit. Leave the training source, branch, local edits, environment and job templates intact. Do not pull, merge, reset or switch the training checkout. The schedules are final. No solver installation or recomputation is needed.

From the downloaded `Dec_25_sl_schedule/` directory, run this with Python and PyYAML. Save stdout as a JSON manifest in a private, persistent experiment directory outside the downloaded files. Reuse that directory on subsequent invocations. The manifest holds **overrides** for the original launcher. Keep the full model specifications and [fixed-token plans](perstep_fixed_schedule/fixed_token_schedules.json) available for validation.

```python
import json
import re
from pathlib import Path

import yaml

plans = json.loads(Path("perstep_fixed_schedule/fixed_token_schedules.json").read_text())
ft = plans["runs"]
assert plans["stage_solver"] == "exact_discrete" and plans["steps"] == 19200
assert len(ft) == 6 and len({p["reference"]["run_id"] for p in ft}) == 6
jobs = []
for model in ("dense", "moe"):
    rows = {p["lr_shape"]: p for p in ft if p["model"] == model}
    assert set(rows) == {"cons", "warmup_lineardecay", "wsd"}
    linear = rows["warmup_lineardecay"]
    spec = Path("stages_K_ablation", f"{model}_minmax_staged_3_10_20-warmup5_linear95_lr-constant-bs.md").read_text()
    blocks = re.findall(r"^```yaml\n(.*?)\n```$", spec, re.M | re.S)
    assert len(blocks) == 3
    for k, block in zip((3, 10, 20), blocks):
        fixed = yaml.safe_load(block)["fixed"]
        name = linear["reference"]["name"].replace("staged_5-", f"staged_{k}-")
        assert len(fixed) == 6 and len(fixed["seq_len_scheduler.lengths"]) == k
        assert f"`{name}`" in spec and linear["reference"]["run_id"] in spec
        jobs.append(dict(family="fixed_batch", model=model, k=k, lr_shape=linear["lr_shape"],
                         peak_lr=linear["peak_lr"], project_path=linear["project_path"],
                         reference_id=linear["reference"]["run_id"], run_name=name, fixed=fixed))
    for p in rows.values():
        assert p["tags"] == ["baseline"] and len(p["stages"]) == 5
        assert len(p["fixed"]) == 10
        jobs.append(dict(family="fixed_tokens", model=model, k=5, lr_shape=p["lr_shape"],
                         peak_lr=p["peak_lr"], project_path=p["project_path"],
                         reference_id=p["reference"]["run_id"], run_name=p["run_name"],
                         tags=p["tags"], fixed=p["fixed"]))
assert len({(j["project_path"], j["run_name"]) for j in jobs}) == len(jobs) == 12
print(json.dumps(jobs, indent=2))
```

## Prepare and check each run

1. Use the server's saved command, YAML and job template for the exact reference. Retrieve `wandb.Api().run(project_path + "/" + reference_id)` and verify the reference name, finished state, 19,200 updates, model, peak LR and full LR curve. The three fixed-batch rows per model share that model's linear reference. Each fixed-token row uses its own matching reference. Keep the entity `dynamic_seq_length` and the exact project in each row.
2. Resolve a single LR point. Merge only the row's dotted keys into the base YAML's `fixed` mapping. Eliminate conflicting sweep and CLI overrides. Compare resolved settings with W&B and the model specification. Preserve the training data and order, both manifest hashes, tokenizer, architecture, optimizer, initialization, seed 42, precision, parallelism, validation, checkpointing and logging. Start fresh runs from random initialization. Give each a unique ID, its exact new name and an isolated output directory. Never load a reference checkpoint.
3. Check online W&B access for the target project and run the server's dry run for each config. With the original wrapper, use `python scripts/check_wandb_access.py dynamic_seq_length "$PROJECT"` and `python scripts/train.py "$CONFIG" --nproc 8 --dry-run` from the training checkout. Verify the original one-node, eight-H200 layout, memory for every length and microbatch pair including validation, and storage for ten full checkpoints per run.
4. Check all 19,200 updates against the corresponding tables, including both sides of every boundary. Step b uses the old length and step b+1 uses the next length. Require `8 × microbatch × accumulation = global_batch`. For fixed batch, keep 256 sequences and the original 960-step warmup with 95% linear decay. For fixed tokens, require `global_batch × seq_len = 1,048,576` on every step. Both constant-LR plans start at 1,024 and switch to 2,048 at step 941.
5. Keep `progress_mode = flops` and training `token_budget = 0`. Use integer arithmetic to sum `global_batch × seq_len × (flops_c1 + flops_c2 × seq_len)` over updates. The sum must first reach the row's exact `fixed.flops_budget` at step 19,200. Check the nominal token total, 51 validation steps and ten checkpoint steps against the corresponding specification. Avoid rounding large integers through a float or a JSON tool with limited numeric precision.

## Submit once and supervise through completion

- Maintain a single durable status file keyed by `(project_path, run_name)`. Record reference ID, code revision, resolved config, output path, job IDs, W&B URLs, last complete checkpoint and verification state. Before each submission or retry, lock the status file and check the queue, accounting, output directories and W&B for matching attempts. Record the submission intent and then the job ID immediately. A queued job may have no W&B record. Adopt matching live jobs and verify finished ones. Preserve any conflicting attempt and flag that row.
- Use the site's existing scheduler, approved account, allocation and concurrency policy. Queue or stagger all eligible rows automatically. Check W&B access inside each allocation. Use the original in-allocation command `python scripts/train.py "$CONFIG" --nproc 8` or its verified local equivalent. For fixed-token rows only, set `WANDB_TAGS=baseline` on the command and every restart, remove inherited tags and verify that W&B shows only `baseline`. Keep the fixed-batch launch environment separate.
- Follow queueing, initial validation, finite loss, stage changes, checkpoint writes and termination. Keep supervision resumable across disconnects. Diagnose failures from job state and logs. After confirming the old workers exited, recover transient failures from the same run's latest complete checkpoint with the original resume procedure. Verify restored data position, step, FLOPs, LR, length and batch. If no checkpoint exists, preserve logs and restart from the same initialization after fixing the cause. Avoid repeated retries of deterministic failures.
- Continue independent runs while resolving blockers. Escalate only missing access, ambiguous ownership or a required change to approved settings. Report the affected rows and the decision needed. Do not stop at dry runs, submission or the first loss.

## Verify and report

For every row confirm successful job exit, step 19,200, exact local FLOPs and nominal tokens, and ten complete checkpoints including the final one. Check **unsampled** W&B history across attempts for validation indices 0–50 at the specified updates with both `validation_metrics/loss_fixed` and `validation_metrics/loss_aligned`. Reconcile with local logs and re-read after a delay if syncing lags. Keep unresolved rows open.

Return one 12-row table with model, family, K, LR curve, peak LR, job IDs, status, final step, checkpoint and validation counts, output directory and W&B links. List recoveries and any remaining blockers. Leave scientific comparisons to the researcher.
