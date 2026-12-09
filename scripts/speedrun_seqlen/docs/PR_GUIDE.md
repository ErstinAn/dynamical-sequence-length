# PR_GUIDE: turn passed results into a modded-nanogpt pull request

Note (2026-12-09): the current campaign measures on 8xH200. Upstream records are timed on 8xH100, so a PR needs the maintainers (or an H100 machine) to confirm the time. The steps below still apply; replace "H100" with the hardware you used and state it clearly.

Use this guide only after `RUNBOOK.md` Section 5 passes for a track. Make one PR per track. Do not push, fork or open a PR until the user approves. Show the user the branch, the diff and the README first.

Upstream: https://github.com/KellerJordan/modded-nanogpt. Look at recent record PRs (#360 ANVIL2 for Track 1; #188 for Track 2) and copy their layout.

## 1. Rules to check before you write anything

1. All runs count. Do not remove a run because of its loss, and do not pick a seed. Use unseeded runs (no `TRAIN_SEED`) for the submitted pool.
2. Mean val loss < target with one-sided p < 0.01: 3.28 for Track 1, 2.92 for Track 2.
3. The new record must be faster than the current record on the same machine. Put baseline runs of the current record in the PR, interleaved in the same session.
4. If the PR uses part of the loss buffer, it must be better than a plain step-count cut at equal loss. The `t1_cut` / `t2_cut` arms give this comparison.
5. The train and validation token streams must not change. Our changes do not change them.

## 2. Make the schedule the default (no environment variables in the submission)

A record must run with `bash run.sh` (Track 1) or `torchrun ... train_gpt.py` (Track 2), with no extra environment variables. After the code edits below, run the candidate again (≥ 3 runs, no env vars). Check that loss and time match the validated runs.

### Track 1 (in a branch from upstream `master` at `4ea6b93` or later; rebase if upstream moved)

1. Apply `patches/track1_window_schedule.patch`.
2. In `track_1_short/config.py`:
   - Change the default `NUM_SCHEDULED_ITERATIONS` from `"1122"` to `"1103"`.
   - Make the window schedule the default. Replace `WINDOW_SCHEDULE = None` with:
     ```python
     # Attention-window schedule from the compute-optimal sequence-length rule (eq. 13 of
     # "Sequence-Length Scheduling"), rho = 3e-3, with a 13-block ramp stage before the jump to 20.
     # (start fraction of total steps, ws_short, ws_long) in BLOCK_SIZE units.
     WINDOW_SCHEDULE = [(0.0, 1, 3), (0.268, 2, 4), (0.4338, 2, 5), (0.6189, 3, 7),
                        (0.7596, 4, 9), (0.8015, 6, 13), (0.8191, 6, 20)]
     ```
     Keep the env override only if the maintainers like it. Otherwise remove it.
   - Update the comments that say the schedule is 1122 steps.
3. `WARMUP_STEP_BUDGET = 48` in `perf/cuda_graphs/capture_plan.py`: keep it. Explain it in the README. The warmup is untimed, and the schedule has more window transitions.
4. Add `records/track_1_short/<YYYY-MM-DD>_SeqLenSchedule/` with:
   - `README.md` (Section 3);
   - `this_pr/`: logs of the submitted candidate runs (`logs/<uuid>.txt` files written by train_gpt.py);
   - `baseline/`: logs of the record #92 runs from the same session;
   - optionally `step_cut/`: the `t1_cut` logs.
5. In the top-level `README.md`, add a row to the Track 1 table: number 93, the time in minutes (mean candidate time / 60, 3 decimals, as in row 92), a one-line description ("Compute-optimal attention-window schedule (seq-len scheduling, eq. 13); 1194 → 1175 steps"), the date, the log link, the PR link (fill in after you open it), and the contributors (ask the user for the GitHub handles).

### Track 2

1. Add `records/track_2_medium/<YYYY-MM-DD>_SeqLenSchedule/train_gpt.py`, from `track2/train_gpt.py`, with the schedule as default:
   - Replace the env reading with a constant, and make the extension keep the last window:
     ```python
     # Attention-window schedule from eq. (13) of "Sequence-Length Scheduling", rho = 3e-3,
     # windows up to the validation window (27 blocks). (start fraction, ws_short, ws_long).
     _WS = [[0.0, 1, 3], [0.1668, 2, 4], [0.25, 2, 5], [0.5406, 3, 6], [0.6419, 3, 7],
            [0.7106, 4, 8], [0.7955, 5, 11], [0.8751, 11, 27]]
     ```
     In `get_ws`, remove the `os.environ.get("WS_EXT_LAST")` condition, so the extension always uses `_WS[-1]`.
   - Restore `num_scheduled_iterations: int = 4700` as a plain constant.
   - FA3 loader: if `t2_orig` showed that the original `varunneal/flash-attention-3` kernel works and has the same speed, restore the original line. This makes the diff to the record minimal. If not, keep the pinned `devenpzak/flash-attn3-12864` loader. State in the README that it is the Track 1 record's kernel, and give the baseline time measured with the same loader.
   - Keep the `get_transition_steps` change (window, batch or MTP change). It only adds untimed warmup steps. For the record schedule, it gives the same steps.
2. Put the candidate logs, the baseline logs and the step-cut logs in the folder, as in Track 1.
3. Add row 19 to the Track 2 table in the top-level `README.md`. Do the same as for Track 1.

## 3. Record README (both tracks)

Keep it short and factual. Use these sections:

1. **Change**: one paragraph. Only the attention-window (context-length) schedule changes; for Track 1, the step count also changes. Batch, lr, data and architecture are the record's. Cite the method: the compute-optimal sequence-length rule (eq. 13), with fixed tokens per step. Per step it minimizes a variance-floor term and a truncation-bias term √(H/s − 1) (H = validation window) under the attention-compute budget. The solver is `sched/opt_schedule.py` (Track 1) or `sched/opt_schedule_t2.py` (Track 2). You can add these files to the record folder.
2. **Why it helps**: short windows early (cheap attention, little loss); a window equal to the validation window in the low-lr tail (most of the gain). Give the numbers from REPORT.md Section 3/4a, labelled as H200 development runs.
3. **Results on 8x H100**: a table with n, mean loss, sd, p-value and mean time for the candidate, the baseline and the step cut. Then the python snippet in the style of the Track 2 record README: `scipy.stats.ttest_1samp(losses, target, alternative="less")`, losses, times.
4. **Stability** (Track 1): the earlier variant without the ramp stage diverged once in 20 runs, and the ramp stage fixes this. Give the H100 count (k of n diverged; all runs counted).
5. **Reproduce**: the command, the requirements (same as record #92), and the data (`python data/cached_fineweb10B.py 9` for Track 1; 36 for Track 2).

## 4. Commit and PR

- One commit per track is enough. Message: `Track 1 record: compute-optimal attention-window schedule (1194 -> 1175 steps)`. For Track 2, adapt it.
- The PR title is the same as the commit message. The PR body is a short summary, plus the H100 table, plus a link to the record README.
- Before you open the PR, show the user `git diff --stat`, the README and the table, and ask for approval. The user opens the PR from their GitHub account, or tells you to do it with `gh pr create`.
- Do not put cluster paths, account names or personal data in the code, logs or README. The logs contain host names: check them and remove them only if the user asks.
