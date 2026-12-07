# FLOPs progress axis: change summary and merge guide

On `main` since commit `11e5acb` (parent `bf0fd29`). Merge `origin/main` into your branch to get it.

## What changed

The main trainer (`SequenceExperimentTrainer`) can now measure training progress in FLOPs or in tokens.

- The default is `progress_mode: tokens`. Tokens mode gives the same plan, logs, receipts, and checkpoints as before.
- With `progress_mode: flops`, one optimizer step adds `global_batch * (flops_c1 * seq_len + flops_c2 * seq_len**2)` FLOPs.
- In FLOPs mode, the measure controls these items:
  - the budget (`flops_budget`)
  - the ten checkpoint steps
  - the validation steps (`validator.token_intervals`)
  - the final budget check
  - the W&B x-axis of train loss and val loss (`n_flops_seen`)
- `n_tokens_seen` is logged in both modes.
- The sequence length and batch schedules do not change. They depend only on the step.

### Configuration

```yaml
fixed:
  progress_mode: flops      # default: tokens
  flops_budget: 123456789   # FLOPs mode only. Leave token_budget unset or 0.
  flops_c1: 1               # integer, >= 0
  flops_c2: 3               # integer, > 0
```

These rules are enforced:

| Mode | c1, c2 | Budget field | Other |
|---|---|---|---|
| `tokens` | must be `1, 0` | `token_budget` > 0, `flops_budget` = 0 | none |
| `flops` | integers, `c1 >= 0`, `c2 > 0` | `flops_budget` > 0, `token_budget` = 0 | `smoke_test` must be false. A warning shows the formula at start. |

`training.steps` must be the first step where the cumulative measure reaches the budget. This rule applies in both modes.

## Changed files

| File | Change |
|---|---|
| `torchtitan_dynamic_seq_len/token_progress.py` | New `validate_progress_mode()` and `progress_increment()`. New fields in `TokenPlan`: `unit`, `token_cumulative`, and `coefficients`. New `TokenPlan.tokens` property and `progress_for_tokens()` method. `TokenPlan.build()` takes new keyword arguments `token_increments` and `coefficients`. `TokenMilestone` has a new `flops` field and a `record()` method. `record()` replaces `asdict()` for receipts. `TokenCheckpointManager.save()` compares against `plan.tokens`. |
| `torchtitan_dynamic_seq_len/experiment.py` | New config fields: `progress_mode`, `flops_budget`, `flops_c1`, `flops_c2`. New `Config.validate_progress()`, which also sets `metrics.x_axis`. `build_token_plan()` builds a FLOPs plan in FLOPs mode. `ExperimentValidator.validate_milestone()` logs `validation_metrics/target_flops` in FLOPs mode, and its receipt uses `milestone.record()`. New trainer methods `_attach_progress_metrics()` and `_progress_state()`. `state_dict()` and `load_state_dict()` use `_progress_state()`. In FLOPs mode the checkpoint state has these extra keys: `progress_mode`, `flops_budget`, `flops_coefficients`, `n_flops_seen`. The error message changed to "Checkpoint progress budget or cumulative count differs from this run." |
| `torchtitan_dynamic_seq_len/token_metrics.py` | New `X_AXES`. `define_token_axes(container, axis="n_tokens_seen")` takes the axis. New `Config.x_axis` (the trainer sets it; do not set it by hand). New `flops_for_tokens` attribute and `_progress_metrics()` method. `log()` and `log_validation()` add `n_tokens_seen`, and in FLOPs mode also `n_flops_seen`. |
| `scripts/train.py` | `main_preflight()`: `token_budget` is required only in tokens mode. FLOPs mode requires `flops_budget`, `flops_c1`, and `flops_c2`. |
| `tests/test_token_progress.py` | `token_trainer()` takes `flops=`. New `FlopsProgressTest` class with five tests. |
| `docs/flops_progress_merge_guide.md` | This file. |

No other file changed. The `DynamicSeqLenTrainer`, `DynamicSeqBSTrainer`, and scheduler code did not change.

## Probable conflict areas

Read these areas carefully if your branch changes validation or metrics. For example, a new `aligned_loss` in validation can conflict here.

1. **`ExperimentValidator.validate_milestone()` in `experiment.py`**
   - The `extra_metrics` key `validation_metrics/target_tokens` is now `validation_metrics/target_{unit}`.
   - The receipt is now `{**milestone.record(), **self.last_result}`. It is no longer `asdict(milestone)`.
   - Keep both edits and add your new metrics. If your branch adds keys to `self.last_result`, they still go into the receipt.
2. **`LOSS_KEYS` in `token_metrics.py`**
   - Only the keys in `LOSS_KEYS` are plotted against the progress axis in W&B.
   - If you add a new loss key (for example `validation_metrics/aligned_loss`), add it to `LOSS_KEYS`. Then it uses the same x-axis as the other losses in both modes.
   - `tests/test_token_progress.py` checks that `define_metric` is called `1 + len(LOSS_KEYS)` times. It asserts `4` now. Update that number if you add keys.
3. **`TokenMetricsProcessor.log_validation()` in `token_metrics.py`**
   - It now merges `self._progress_metrics()` into `extra_metrics`. Do not replace this with a plain `n_tokens_seen` assignment. If you do, the FLOPs axis is lost for validation rows.
4. **`SequenceExperimentTrainer.state_dict()` / `load_state_dict()` in `experiment.py`**
   - If you added checkpoint keys, add them next to `**self._progress_state(...)`. Keep the check that uses `_progress_state(plan.tokens[step])`.
5. **Code that reads `token_plan.cumulative` as tokens**
   - In FLOPs mode, `token_plan.cumulative` holds FLOPs. Use `token_plan.tokens` for token counts.
   - Use `milestone.tokens` for tokens, and `milestone.threshold` or `milestone.flops` for the plan unit.
   - Search your branch for `token_plan.cumulative`, `.threshold`, and `asdict(` near milestones.

## Merge procedure

```bash
git fetch origin
git switch <your-branch>
git stash            # only if you have uncommitted work
git merge origin/main
# resolve conflicts as described above
git stash pop        # if you stashed
```

If you rebase instead of merge, the conflict areas are the same.

## Test

Use the Python environment that has `torchtitan` installed. Run from the repository root:

```bash
python -m unittest tests.test_token_progress           # main tests for this change
python -m unittest discover -s tests -t .              # full suite
```

Expected result at `11e5acb`: the full suite gives `Ran 76 tests ... OK (skipped=1)`. Your branch can add more tests.

After the merge, check these points:

1. All old `TokenPlanTest`, `TokenMetricsTest`, and `TokenCheckpointTest` tests pass. They show that tokens mode did not change.
2. All `FlopsProgressTest` tests pass.
3. If you added a validation metric, check one more time. A validation row in FLOPs mode must contain `n_tokens_seen`, `n_flops_seen`, and your new metric. You can extend `test_flops_logs_checkpoints_and_resume`, which calls `log_validation` at the end.
4. Optional, with a GPU: run the smoke config (`configs/smoke.yaml`, tokens mode). Its `token_plan.json` must have the same content as before the merge.

## Not verified

- No GPU run and no real W&B run used FLOPs mode yet.
- The `scripts/train.py` preflight change has no unit test.
