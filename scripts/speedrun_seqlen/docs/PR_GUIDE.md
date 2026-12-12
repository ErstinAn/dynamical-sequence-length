# PR_GUIDE: turn Track 2 results into a modded-nanogpt pull request

Use this guide only after experiment T2X (`RUNBOOK.md`) passed for the schedule you submit (A or B). Do not push,
fork or open a PR until the user approves. Show the user the branch, the diff and the README first.

Upstream: https://github.com/KellerJordan/modded-nanogpt. Copy the layout of the current Track 2 record
(`records/track_2_medium/2025-12-31_BulkSmallTrackTransfer/`, PR #188) and of recent record PRs.

## 1. Rules to check before you write anything

1. All runs count. Do not remove a run because of its loss. Seeds are fixed in advance (T2X: `TRAIN_SEED` 1-8, one
   per round, the same for every arm); never pick seeds after seeing results. If the PR keeps the `TRAIN_SEED` hook,
   say so; it changes nothing when the variable is unset.
2. Mean val loss < 2.92 with one-sided p < 0.01.
3. The new record must be faster than the current record on the same machine. The T2X `t2x_base` runs are the
   baseline: each round ran all arms on one node, so give the time gain paired by round, and the node count.
4. If the PR uses part of the loss buffer, it must be better than a plain step-count cut at equal loss or time.
   The `t2x_cut` arm (4640 steps, same time as A and B) gives this comparison (`A/B_below_stepcut_line`).
5. The train and validation token streams must not change. Our change does not change them.
6. Official times are measured on 8xH100 (SXM). Say which hardware you used.

## 2. Code (no environment variables in the submission)

A record must run with `torchrun --standalone --nproc_per_node=8 train_gpt.py`, with no extra environment variables.
The submitted logs must embed the submitted code, so after the edits below run the PR code again (8 runs, or
re-run T2X with the PR file in place of `$WORK/t2/train_gpt.py`, same seeds and one node per round). Check that loss and time match the T2X runs.

Start from the code in the record log (`track2/train_gpt_record.py`, byte-identical to the log of PR #188). The
upstream `train_gpt_medium.py` at master is **not** the same: it differs in the validation-loss path (and in comments).
Ask the maintainers which file the PR should change, and give the diff to the record log in the README.

Edits to `track2/train_gpt.py`:

1. Replace the env reading with a constant (schedule A shown; for B use `T2_SCHED_B` of `scripts/arms.sh`):
   ```python
   # Attention-window schedule from the compute-optimal sequence-length rule of "Sequence-Length Scheduling"
   # (eq. 13, rho = 3e-3), windows up to the validation window (27 blocks). (start fraction, ws_short, ws_long).
   _WS = [[0.0, 1, 3], [0.1668, 2, 4], [0.25, 2, 5], [0.5406, 3, 6], [0.6419, 3, 7],
          [0.7106, 4, 8], [0.7955, 5, 11], [0.8751, 11, 27]]
   ```
   In `get_ws`, remove the `os.environ.get("WS_EXT_LAST")` condition, so the extension always uses `_WS[-1]`.
2. Restore `num_scheduled_iterations: int = 4700` as a plain constant (no `NUM_SCHED`). Keep or remove the
   optional `TRAIN_SEED` hook (two lines before the model init); if removed, the PR runs are unseeded like the record.
3. FA3 loader: restore the record's `varunneal/flash-attention-3` line if it loads on the test machine; then the diff
   to the record is the schedule only. Otherwise keep the pinned `devenpzak/flash-attn3-12864` loader (the Track 1
   record's kernel) and say so; the baseline time must use the same loader.
4. Keep the `get_transition_steps` change (window, batch or MTP-shape change). It only adds untimed warmup steps;
   for the record schedule it gives the same steps.

## 3. Record folder

`records/track_2_medium/<YYYY-MM-DD>_SeqLenSchedule/`:

- `README.md` (Section 4);
- `train_gpt.py` (the PR code), optionally `opt_schedule_t2.py` / `opt_minimax_t2.py`;
- `this_pr/`: the logs of the submitted runs (`logs/<uuid>.txt`, written by train_gpt.py, with the embedded code);
- `baseline/`: the record runs from the same session; `step_cut/`: the `t2x_cut` runs.

The T2X delivery (`reports/h100/<date>_t2x/seqlen_report_t2x.tgz`, `logs/<arm>_<tag>/`) has all these logs. Their
`$WORK` paths are replaced by placeholders; the code and the numbers are unchanged.

Add a row to the Track 2 table in the top-level `README.md`: the next number, the time in minutes (mean time / 60,
2 decimals, as the table), a one-line description, the date, the log link, the PR link, the contributors (ask the
user for the GitHub handles).

## 4. Record README

Keep it short and factual:

1. **Change**: only the attention-window (context-length) schedule changes; batch, lr, data, step count and
   architecture are the record's. Cite the method (the rule and its inputs: the record's tokens per step, learning
   rate schedule and validation window).
2. **Why it helps**: short windows early (cheap attention, little loss); the validation window in the low-lr tail.
3. **Results on 8x H100**: a table with n, mean loss, sd, p-value and mean time for this PR, the baseline and the
   step cut. Then a python snippet in the style of the record README:
   `scipy.stats.ttest_1samp(losses, 2.92, alternative="less")`, losses, times.
4. **Reproduce**: the command, the requirements, and the data (`python data/cached_fineweb10B.py 36`: Track 2 reads
   more than 24 shards).

## 5. Commit and PR

- One commit. Title: `Track 2: compute-optimal attention-window schedule (−X s, −Y% same hardware, n=8)`.
- The PR body is a short summary, the H100 table and a link to the record README.
- Before you open the PR, show the user `git diff --stat`, the README and the table, and ask for approval. The user
  opens the PR from their GitHub account, or tells you to do it with `gh pr create`.
- Do not put cluster paths, account names or personal data in the code, logs or README.
