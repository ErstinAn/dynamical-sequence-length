# RUNBOOK: Track 2 (GPT-2 medium), record vs ρ-based schedule (A) vs minimax schedule (B) vs step cut, 8 rounds on up to 8 nodes (8xH100 each), about 2.5-3 hours with 8 nodes

Audience: a Claude Code session on a GPU cluster with several 8xH100 SXM (80 GB HBM3) nodes. You run everything
alone: explore the cluster, pull the code, set up, submit the jobs, analyse, write the report, push it. Read this file fully once, then work through Sections 1-8 in order.

## 0. Operating rules

1. **Work autonomously.** Do not stop to ask the user for confirmation. Make reasonable decisions, write each one in
   `$WORK/report/LOG_T2X.md` (one line each, UTC date and time), and continue.
2. Stop and ask the user **only** if a blocker has no workaround after you tried the fixes in Section 9. Examples:
   no node with 8x H100 SXM, no file system shared by the login node and the compute nodes, no network for the
   first setup, a driver < 580, no write access for the final push.
3. While jobs are pending or running, **monitor them** every 10-20 min (one run takes ~20-25 min). Do not end the session before the
   report is pushed. React to failures at once (Section 9).
4. **All formal runs count.** Do not delete, rerun or exclude a finished run because of its loss or time. A run that
   crashed for an infrastructure reason (node failure, timeout during compile, out of disk) is retried
   automatically on restart; write the reason in `LOG_T2X.md`.
5. Do not change schedules, seeds, step counts or training code (`$WORK/t2/train_gpt.py` is checked against the record by
   `setup.sh`). Do not add, drop or reorder rounds. Do not override `REQUIRE_GPU`. Never split a round across two nodes
   (`run_round.sh` enforces this).
6. Push only with `scripts/deliver.sh --push` at the end (it commits only `reports/h100/<date>_t2x/`). Do not open PRs
   or post anything.
7. Do not put host names, user names, account names or cluster paths in the report.

## 1. Question

Which rule gives the better attention-window ("sequence length") schedule for the Track 2 record recipe, and does
either beat the record and a plain step cut of the record on the same hardware (each comparison within one node)?

Baseline: the current Track 2 record of https://github.com/KellerJordan/modded-nanogpt: "Bulk transfer short track
features", 2025-12-31, PR #188, 17.35 min on 8xH100, val loss 2.9166 (n = 2), 4700 + 40 = 4740 steps. Our
`track2/train_gpt_record.py` is the code embedded in its log (byte-identical); `track2/train_gpt.py` adds only an
env-selectable window schedule and a pinned FA3 kernel (`track2/changes_vs_record.diff`). Without env vars it runs
the record unchanged.

| Arm | Steps | Schedule | Rule |
|---|---|---|---|
| `t2x_base` | 4740 | record: long window 3, 7, 11, 13, 15, 17, 19, 21, 23 blocks by twelfths, 23 in the extension | — |
| `t2x_A` | 4740 | A, ρ-based | eq. (13) with a variance weight $\rho = 3\times10^{-3}$ (`sched/opt_schedule_t2.py`) |
| `t2x_B` | 4740 | B, minimax | normalized minimax rule of the paper, Section 3.1 (`docs/sequence_length_scheduling.pdf`, eqs. 15-21, Appendix C); no $\rho$ and no other statistical coefficient (`sched/opt_minimax_t2.py`) |
| `t2x_cut` | 4640 | record cut to 4600 + 40 steps (`NUM_SCHED=4600`) | control: same wall time as A and B (H200 development runs: −21 s for both) |

Short / long window in blocks of 128 tokens; switch points as fractions of the 4700 scheduled steps (first step of
the stage in brackets). A and B keep their last window (27 = the validation window) for the 40 extension steps
(`WS_EXT_LAST=1`); the record uses 23 there.

| A | B |
|---|---|
| 0: (1, 3) | 0: (1, 3) |
| 0.1668 [784]: (2, 4) | 0.3598 [1692]: (2, 4) |
| 0.25 [1175]: (2, 5) | 0.5036 [2367]: (3, 6) |
| 0.5406 [2541]: (3, 6) | 0.6247 [2937]: (4, 8) |
| 0.6419 [3017]: (3, 7) | 0.7251 [3408]: (5, 11) |
| 0.7106 [3340]: (4, 8) | 0.8068 [3792]: (7, 15) |
| 0.7955 [3739]: (5, 11) | 0.8715 [4097]: (11, 22) |
| 0.8751 [4113]: (11, 27) | 0.9211 [4330]: (11, 27) |

The same for A and B: the record's batch schedule (131K → 524K tokens), learning rate, sequence length, data stream,
architecture and step count; 8 window stages; short window = min(11, long // 2) (the record's rule); the attention
budget (long-window token pairs: A 0.509 × record, B 0.508 × record); the validation window (27 blocks).
Estimated training FLOPs (`scripts/flops_t2.py`): record 3.774, A 3.543 (−6.1 %), B 3.549 (−6.0 %), cut 3.695 EFLOP
(−2.1 %). The minimax bound $\widehat{R}_B$ (lower is better): record 0.295, A 0.193, B 0.188.

How A is computed: per step, choose the window $s_t$ that minimizes a variance-floor term
$\rho\,\eta_t^2 s/(2\Gamma_{t+1} m_t)$ plus a truncation-bias term $(\eta_t/\Gamma_t)\sqrt{H/s-1}$, under the record's
attention budget, with tokens per step $m_t$ fixed; merge to 8 monotone stages. At $\rho = 3\times10^{-3}$ the budget
does not bind: the variance term alone halves the attention compute.

How B is computed (details in the `sched/opt_minimax_t2.py` docstring):

1. Inputs from the record's own plan: $T = 4740$ steps, tokens per step $m_t$, learning rate $\eta_t$,
   $\varepsilon$ = last $\eta$, $H = 27$ blocks $= 3456$ tokens.
2. The record fixes tokens per step ($n_t s_t = m_t$), so the variance term $F_V$ of eq. (9) does not depend on the
   windows; the weight $\nu$ of eq. (16) is 1, and $\max\{R_V, R_B\}$ reduces to $R_B$ ($\tau = 0$, Appendix C).
3. Minimize $\widehat{R}_B^2 = \sum_t (\beta_t^2/p_t)\, u(s_t)$, $u(s) = \frac{1/s - 1/H}{1/\underline{s} - 1/H}$,
   under the attention budget of schedule A. Solution: $s_t = \mathrm{clip}_{[\underline{s}, H]}\sqrt{w_t/(\lambda m_t)}$.
4. Stages as in Appendix C.2: dynamic programming on $\log s_t$, the final all-$H$ stage kept, round down to blocks;
   the solve budget is scaled so that the staged schedule uses A's attention budget.

Expected values (H200 development runs, `results/h200_dev_runs_t2.csv`; H100 times are ~4 % longer):

| Arm | Loss | Train time (H200) |
|---|---|---|
| record | 2.9171-2.9177 | 995-1002 s |
| A | 2.9191 (sd 0.0006, n = 5) | about −21 s vs record |
| cut (4640 steps) | 2.9197 (n = 1) | about −21 s vs record |
| B | not run yet | expected about −21 s (same attention budget as A) |

## 2. Design

- 8 rounds, 32 timed runs. Round K runs `t2x_base`, `t2x_A`, `t2x_B`, `t2x_cut` once each, all with `TRAIN_SEED=K`
  (K = 1..8; the seed sets the weight init; the data order is fixed), in an order that rotates with K.
- **One round = one job = one exclusive 8xH100 node.** All four runs of a round run on the same node, so the node's
  speed cancels in the paired comparisons (round = node = seed is the block). Different rounds may (and should) run
  on different nodes in parallel: with 8 nodes, all rounds run at the same time. With fewer nodes, some nodes run
  two rounds one after the other (each round still on one node).
- All nodes must be the same type: 8x H100 80GB HBM3 (SXM), same driver. `run_arm.sh` checks the GPU type and the
  driver; `analyze.py` checks that all runs report the same GPU and driver.
- Fixed sample size: all 8 rounds always run; do not stop early, do not add rounds.
- The seed hook (`TRAIN_SEED`, `track2/train_gpt.py`) is the only addition to the record besides the window
  schedule; unset, the code runs the record unchanged (the record itself is unseeded: torch's default seed).
- Every run validates every 250 steps off the clock (the record's setting), so the loss curves come from the timed
  runs. No separate curve runs.
- Tests: A, B vs record time, paired by round (one-sided t; Welch unpaired as a secondary number); A, B p(mean < 2.92)
  (one-sided t); A, B vs the step cut: the record's own loss-vs-time line through (cut) and (record), read at A's and
  B's mean time (A or B must lie below it), plus a one-sided Welch test of A, B loss < cut loss; B − A loss and time
  (paired by round and Welch, two-sided); divergences.

## 3. Time

| Phase | Wall time |
|---|---|
| Explore the cluster, clone, setup (`setup_env.sh`, `setup.sh`: venv, 36 FineWeb shards) | 20-40 min |
| One round = 4 runs on one node (~17.4 min training + ~1 min validation + 2-5 min compile/warmup each; the first run on a node compiles 15-30 min) | about 1.7-2 h |
| 8 rounds on 8 nodes in parallel (plus queue wait) | about 2 h |
| Report, delivery, push | about 20 min |

With N < 8 nodes: about ceil(8/N) × 2 h. A single node (`campaign.sh t2x`) takes about 12-13 h.

## 4. Steps

1. **Explore the cluster** (read-only first). Find the scheduler and the 8xH100 nodes, and write what you find in
   `LOG_T2X.md` (no host names in the report): Slurm (`sinfo -o "%P %N %G %t %l"`, `squeue -u $USER`,
   `sacctmgr -nP show assoc user=$USER format=account,partition,qos`, `scontrol show partition`), PBS/Torque
   (`qstat -Q`, `pbsnodes -a`), LSF (`bqueues`, `bhosts`), Kubernetes or others; or plain SSH to nodes (then
   `nvidia-smi` on each). Find: the partition / queue and the GPU resource name for 8x H100 SXM, the account / QoS,
   the wall-time limit (one round needs ≥ 2.5 h; ask for 3-4 h), the max number of jobs or nodes you may use, and a
   file system that the login node and all compute nodes share (for `$WORK`) plus a node-local disk (for
   `LOCAL_CACHE`). Check one compute node: `nvidia-smi --query-gpu=name,driver_version --format=csv` shows 8x
   `NVIDIA H100 80GB HBM3`, driver >= 580.
2. **Set up once** (on a node with internet, usually the login node; it needs no GPU):
   ```bash
   git clone https://github.com/ErstinAn/dynamical-sequence-length.git   # or: git pull
   cd dynamical-sequence-length/scripts/speedrun_seqlen
   export WORK=/shared/fs/seqlen_t2x               # visible from all compute nodes; ~30 GB
   bash scripts/setup_env.sh && bash scripts/setup.sh
   ```
3. **Submit 8 jobs**, one per round K = 1..8; each job takes one whole node (all 8 GPUs, exclusive) and runs
   ```bash
   export WORK=/shared/fs/seqlen_t2x LOCAL_CACHE=<node-local disk>/seqlen-cache
   bash <package>/scripts/campaign.sh round K >> $WORK/campaign_t2x_rK.log 2>&1
   ```
   Slurm: fill the `FILL_ME` lines of `scripts/slurm_round.sbatch` and run
   `for K in 1 2 3 4 5 6 7 8; do sbatch --export=ALL,WORK=$WORK,PKG=$PWD,LOCAL_CACHE=<node-local dir> scripts/slurm_round.sbatch $K; done`.
   Other schedulers: write the same job in their syntax (one node, 8 GPUs, exclusive, the wall time from step 1).
   Do not request a node list unless a node is known to be bad.
4. **Monitor**: the scheduler queue, `ls -t $WORK/runs | head`, `tail -2 $WORK/runs/<newest>.out`,
   `tail $WORK/campaign_t2x_r*.log`, and `python scripts/analyze.py $WORK t2x` for interim statistics (do not act on
   interim results).
5. **Failed job** (node failure, wall time, timeout): resubmit the same round K. On the same node, finished runs are
   skipped. On another node, `run_round.sh` moves the round's earlier logs to `$WORK/runs_moved/` and reruns the
   whole round there (a round never spans two nodes). Write the reason in `LOG_T2X.md`.
6. When all 8 rounds are finished: `source $WORK/env.sh && WORK=$WORK python scripts/report_t2x.py`.

## 5. Setup notes

- `setup_env.sh` needs Python 3.12. If none is found, install one with `uv` or `conda`, or set `PYTHON=/path/python3.12`.
- If a CUDA 13 toolkit exists (`module avail cuda`, `/usr/local/cuda-13*`), set `CUDA_HOME` to it before
  `setup_env.sh`; otherwise the script installs the CUDA 13 runtime and headers from pip. Both work.
- torch is `2.10.0+cu128` stable (the record used a torch 2.10 nightly; we run the record itself as the baseline on
  the same stack, so the comparison is fair).
- `env.sh` sets `HF_HUB_OFFLINE=1`: the FA3 kernel and the tokenizer are pre-cached.
- `WORK` must be on a file system that all compute nodes see (venv, data, code, logs). `LOCAL_CACHE` must be on a
  node-local disk (compile caches). On a network file system, compiles took 5-18 min per shape.
- Track 2 reads more than 24 train shards (24 ran out at step 4722); `setup.sh` downloads 36 and checks them.

## 6. Checks

1. First finished runs: `grep -E "^gpu=|^arm=|Sampling steps|step:4[67][0-9]0/" $WORK/runs/t2x_*.out`: H100 x8;
   `TRAIN_SEED` = the round number; `t2x_A` and
   `t2x_B` show their `WS_SCHEDULE=` and `WS_EXT_LAST=1`, `t2x_cut` shows `NUM_SCHED=4600`, `t2x_base` none;
   the warmup line of A contains 784, 1175, 2541, 3017, 3340, 3739, 4113 and that of B 1692, 2367, 2937, 3408, 3792,
   4097, 4330; final step 4740 (base, A, B) / 4640 (cut); loss about 2.917-2.920; train_time about 1000-1045 s.
2. `analyze.py` / `report_t2x.py` print the checks: `plan_complete`, `each_round_on_one_node`,
   `same_gpu_and_driver_everywhere`, `seeds_match_rounds`, `all_runs_valid`,
   `schedules_applied` (warmup steps contain the expected window changes), `A/B_no_divergence`,
   `A/B_p_below_target<0.01`, `A/B_faster_than_record(p<0.01)`, `A/B_below_stepcut_line`. N/A = data missing.
3. Open `fig_t2x_time.png`, `fig_t2x_flops.png`, `fig_t2x_windows.png`, `table_t2x.png`. Fix layout problems
   (overlaps, clipped text) in `report_t2x.py` if any; the left-panel zoom is `ZOOM` (default 0.2 = last 20 %).

## 7. Report

Write `$WORK/report/REPORT_T2X.md` (ASD-STE100 style: short sentences, active voice, one fact per sentence;
formulas in LaTeX `$...$`):

1. Summary (4-6 sentences): the question; the two rules in one sentence each; A and B vs record (time in s and %,
   p); A and B loss and p(< 2.92); A and B vs the step cut (loss difference, p; seconds ahead of the record's step-cut
   line); B − A loss and time with p; a clear verdict for each question ("B better", "A better", or "no significant
   difference at n = 8").
2. Figures: `fig_t2x_time.png`, `fig_t2x_flops.png`, `fig_t2x_windows.png`, `table_t2x.png`, each with one caption.
   Say that the left panel is zoomed and shows the mean over runs of the off-clock validation every 250 steps.
3. Table from `RESULTS_T2X.md`.
4. Method: Section 1 of this file (both schedules, both rules, the step-cut control).
5. Checks and run history: every check with PASS/FAIL/N/A; every failed, retried or diverged run.
6. Limitations: n = 8 per arm; rounds on different nodes (time compared within a round); seeded weight init (the
   record is unseeded); FLOPs are an analytic estimate
   (`scripts/flops_t2.py` docstring); A and B change the window of the 40 extension steps to 27 (the record: 23);
   torch 2.10.0+cu128 stable instead of the record's nightly; the step-cut line assumes loss is linear in time
   between 4640 and 4740 steps.
7. Environment: GPU, driver, torch, CUDA runtime, dates, package commit (`git rev-parse --short HEAD`), no host names.

## 8. Delivery and push

```bash
WORK=$WORK bash scripts/deliver.sh --push
```

It copies the report files into `reports/h100/<UTC date>_t2x/` of the repository, adds a sanitized run archive
(`seqlen_report_t2x.tgz`: `runs/*.out`, the full trainer logs `logs/<arm>_<tag>/<run id>.txt` with the embedded
source, the job logs `campaign_t2x_r*.log` and any `runs_moved/`; node hash → `node-1`, `$WORK` / `$HOME` paths replaced, host- and user-name check),
commits, rebases on the remote and pushes. Node hashes become `node-1` .. `node-N` everywhere. Check that it prints
`full logs: 32`. If the push to the current branch is
refused, it pushes branch `results/t2x-<date>` instead. If both fail (no write access), report it; the delivery
directory is ready for a manual push.

## 9. Known problems and fixes

| Symptom | Cause | Fix |
|---|---|---|
| `ABORT: need 8x H100 80GB HBM3` (exit 3) | node is not 8x H100 SXM | resubmit to the right partition / GPU type; never override `REQUIRE_GPU` |
| `ABORT: driver ... < 580` | old driver | use another node with driver >= 580 |
| `get_kernel` 401 / kernel download error | HF kernel namespace rejects anonymous calls | `setup_env.sh` pre-seeds the cache; check `$HF_HOME/hub/kernels--devenpzak--flash-attn3-12864` exists and `HF_HUB_OFFLINE=1` |
| `libcudart.so.13` not found | CUDA 13 runtime missing | rerun `setup_env.sh` (pip wheels) or set `CUDA_HOME` to a CUDA 13 toolkit |
| NaN / strange loss in every arm | torch nightly | must be `2.10.0+cu128` stable |
| all arms ~35 % slow | driver < 580 | use a node with driver >= 580 |
| run stops at step ~4722, no final loss | train data exhausted | need 36 shards (`setup.sh`) |
| warmup > 45 min | compile cache on network FS | `LOCAL_CACHE` on node-local disk |
| exit 124 | `RUN_TIMEOUT` (60 min) hit | check `LOCAL_CACHE`; resubmit the round (the run is retried, the old log is kept as `.attempt<k>`) |
| `round K: earlier logs are from node ...` | the round was resubmitted to another node | normal; its earlier logs are kept in `$WORK/runs_moved/`; log it |
| a round's job ends at the wall time | limit too short | resubmit with a longer limit (≥ 3 h) |
| `each_round_on_one_node` FAIL | logs copied by hand | never move `.out` files between rounds; resubmit the round |
| host name in a job log | scheduler output | write the job output to `$WORK/campaign_t2x_rK.log` without `hostname`; `deliver.sh` refuses deliveries with the host name |
| `setup.sh`: `train_gpt.py does not match` | package files changed | `git status`; restore the package files, do not edit them |
| A or B diverges (loss > 2.97 or NaN) | schedule | do not edit; it counts; report it |
| out of disk | compile caches | clean `$LOCAL_CACHE` only when no run is active |
| node lost for good | hardware | resubmit its round; it reruns completely on the new node (`run_round.sh`) |
