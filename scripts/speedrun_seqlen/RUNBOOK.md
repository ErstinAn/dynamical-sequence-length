# RUNBOOK: end-to-end 8xH200 comparison of sequence-length schedules vs the current speedrun records

Audience: a Claude Code session on a GPU server with 8xH200 nodes. You run the whole job alone, from an empty
machine to the final report. Read this file fully once, then work through Sections 1-7 in order.

## 0. Operating rules

1. **Work autonomously.** Do not stop to ask the user for confirmation. Make reasonable decisions, write them down in
   `$WORK/report/LOG.md` (one line each, with date and time), and continue.
2. Stop and ask the user **only** if a blocker has no workaround after you tried the fixes in Section 8. Examples:
   no node with 8 H200 GPUs, no network for the first setup, no Slurm account or quota, a driver < 580 on every node.
3. While jobs run, **monitor them**. Do not end your session while a job is pending or running. Check the queue and the
   newest log about every 5-15 minutes. React to failures at once (Section 8).
4. **All formal runs count.** Do not delete, rerun or exclude a finished run because of its loss or time. A run that
   crashed for an infrastructure reason (node failure, timeout during compile, out of disk) may be rerun; log the reason.
5. Do not set `TRAIN_SEED`. Do not change the schedules, step counts or code. Do not override `REQUIRE_GPU` (`campaign.sh t1h100` sets it to H100 itself).
6. Do not push, open PRs or post anything. The deliverable is the report directory (Section 7).
7. Do not put host names, user names, account names or cluster paths in the final report.

## 1. What you compare

Two tracks of https://github.com/KellerJordan/modded-nanogpt. In each track, three arms run interleaved on one node:

| Arm | Track 1 (GPT-2 small, target val loss 3.28) | Track 2 (GPT-2 medium, target 2.92) |
|---|---|---|
| `*_base` | current record #92 (ANVIL2), pristine upstream code @ `4ea6b93`, 1194 steps | current record 2025-12-31, 4740 steps |
| `*_cand` | ours: attention-window schedule from eq. (13) + 13-block ramp stage, 1175 steps | ours: eq. (13) window schedule up to 27 blocks, 4740 steps |
| `*_cut`  | control: record with steps cut to 1175 (same steps as ours) | control: record cut to 4640 steps (finishes before ours) |
| curves   | `t1_cvbase`, `t1_cvcand`: val loss every 50 steps (not timed) | not needed: timed runs log val loss every 250 steps |

Only the attention-window (context-length) schedule differs between `*_cand` and `*_base` (and the step count in
Track 1). Batch, lr, data stream and architecture are the record's. The Track 1 patch also raises the untimed
CUDA-graph warmup budget from 40 to 48 steps (more window transitions need more warmup shapes); state this in the report. Background: `docs/DEV_REPORT.md`.

Expected values (our earlier development runs on 8xH200):

| Arm | Loss | Train time |
|---|---|---|
| t1_base | 3.2756 (sd 0.0016) | 37.9-38.1 s |
| t1_cand | 3.2764 (sd 0.0016) | 37.27 s (about -0.6 to -0.8 s) |
| t2_base | 2.9174 | 995-1002 s |
| t2_cand | 2.9191 (sd 0.0006) | 981 s (about -16 to -21 s) |
| t2_cut (4640 steps) | 2.9197 (n=1) | 974 s |

## 2. Resources

1. Find 8xH200 nodes. With Slurm: `sinfo -o "%P %N %G %t"`, `sacctmgr -nP show assoc user=$USER format=account,partition,qos`.
   Without Slurm: `nvidia-smi` must show 8 H200 GPUs on the machine.
2. Each run needs a whole node (8 GPUs). Ask for `--gres=gpu:<h200-name>:8 --exclusive`.
3. **Every comparison table must come from one node.** Run Track 1 on one node and Track 2 on another node, in
   parallel if two nodes are available; otherwise Track 1 first, then Track 2 on the same or another node.
4. After the first job of a track starts, note its node and pin later jobs of that track with `--nodelist=<node>`.
   If that node is unavailable for more than ~3 hours, restart the track on a new node: move `$WORK/runs/<track>_*`
   to `$WORK/runs_old_<node>/`, log it, and run the campaign again. Do not mix nodes in one table.
5. Time budget per node: Track 1 about 4-6 h (about 50 runs of 40 s training + 3-6 min compile/warmup each).
   Track 2 about 11-13 h (30 runs of about 17 min training + 3-5 min overhead; the first run compiles 15-30 min).
   If the wall-time limit is shorter, resubmit: the campaign skips finished runs.

## 3. Setup (once; on a node or login node with internet)

```bash
cd <this package>                       # the directory that holds RUNBOOK.md
export WORK=/shared/or/local/dir/seqlen # visible to the compute nodes; ~30 GB (venv 8 GB, data 8 GB, code, logs)
bash scripts/setup_env.sh               # venv: torch 2.10.0+cu128, kernels, CUDA 13 runtime+headers, FA3 kernel cache
bash scripts/setup.sh                   # upstream @4ea6b93 + patched trees + Track 2 code + 36 FineWeb shards
```

- `setup_env.sh` needs Python 3.12. If none is found, install one with `uv` or `conda`, or set `PYTHON=/path/python3.12`.
- If a CUDA 13 toolkit exists (`module avail cuda`, `/usr/local/cuda-13*`), set `CUDA_HOME` to it before
  `setup_env.sh`; otherwise the script installs the CUDA 13 runtime and headers from pip. Both work.
- `env.sh` sets `HF_HUB_OFFLINE=1`: the FA3 kernel and the tokenizer are pre-cached, so compute nodes may be offline.
- Set `LOCAL_CACHE` to a **node-local** disk for every run (compile caches; ~10 GB). On a network file system,
  Track 2 compiles took 5-18 min per shape. Example: `export LOCAL_CACHE=/tmp/$USER-seqlen-cache` (or `$TMPDIR`).

## 4. Smoke test (first job on the Track 1 node)

`campaign.sh t1` starts with three smoke runs (`t1_base`, `t1_cand`, `t1_cvcand` with tag `smoke`). Check them:

- `grep -E "^gpu=|val_loss" $WORK/runs/t1_*_smoke.out`: GPU H200 x8, driver >= 580, final `val_loss` about 3.276.
- t1_base about 38 s, t1_cand about 0.6-0.8 s faster. If both are about 35 % slower than this, the driver is too old.
- `t1_cvcand_smoke` must print a `val_loss` line every 50 steps and finish. If it fails, Track 1 still continues
  (the curve arms are only for the figure); see Section 8.

## 5. Run the campaigns

Slurm (fill the `FILL_ME` lines of `scripts/slurm_campaign.sbatch` first, from Section 2):

```bash
sbatch --export=ALL,WORK=$WORK,LOCAL_CACHE=<node-local dir>,PKG=$PWD scripts/slurm_campaign.sbatch t1
sbatch --export=ALL,WORK=$WORK,LOCAL_CACHE=<node-local dir>,PKG=$PWD scripts/slurm_campaign.sbatch t2
```

No Slurm: `WORK=$WORK LOCAL_CACHE=... nohup bash scripts/campaign.sh t1 > $WORK/campaign_t1.log 2>&1 &` (one track
per machine at a time).

What `campaign.sh` runs (restartable; finished runs are skipped):

- `t1`: smoke (3 runs), then 12 rounds of `t1_base t1_cand t1_cut` (36 runs), then 3 rounds of `t1_cvbase t1_cvcand`.
- `t2`: 6 rounds of `t2_base t2_cand t2_cut`, then rounds 7-12 of `t2_base t2_cand` (30 runs).
- The arm order rotates every round. An unfinished run is retried on restart; the old log is kept as
  `<log>.attempt<k>` and listed by `analyze.py`. Write the reason for each retry in `LOG.md`.
- The sample sizes are fixed in advance. Do not add rounds after looking at the results.

Monitor: `squeue -u $USER`, `ls -t $WORK/runs | head`, `tail -3 $WORK/runs/<newest>.out`, and
`python scripts/analyze.py $WORK t1` (or `t2`) for interim statistics.

`analyze.py` prints the checks: `plan_complete`, `single_node`, `all_runs_valid`, `cand_no_divergence`,
`cand_p_below_target<0.01`, `cand_faster_than_base(p<0.01)`, and `cand_loss_below_cut` (Track 1, equal steps) or
`cand_below_stepcut_line` (Track 2, the record's own loss-vs-time line through the cut and the full run). N/A means
the data for that check is missing.

## 6. Analysis

```bash
source $WORK/env.sh
python scripts/analyze.py $WORK t1; python scripts/analyze.py $WORK t2
WORK=$WORK python scripts/make_report.py t1 t2
```

`make_report.py` writes into `$WORK/report/`:

- `fig_t1_time.png`, `fig_t1_flops.png`, `fig_t2_time.png`, `fig_t2_flops.png`: val loss vs training time and vs
  training FLOPs, ours vs the current record (left: loss during training; right: final loss of every run, mean ± sd).
- `table_t1.png`, `table_t2.png`: the comparison tables as images (for posting).
- `RESULTS_AUTO.md`: tables, tests, checks; `summary_t*.json`; `flops_t*_cum.json`.

Look at every PNG (open the image) and fix layout problems (overlaps, clipped text) in `make_report.py` if any.

## 7. Final report (the deliverable)

Write `$WORK/report/REPORT.md`. Use ASD-STE100 style: short sentences, active voice, one fact per sentence. Content:

1. **Summary** (3-5 sentences): what changed (only the context-length / attention-window schedule, from the
   compute-optimal sequence-length rule, eq. 13), the time gain per track in s and %, the loss and its p-value,
   the FLOP reduction, and that all numbers are 8xH200 measurements with the record re-run on the same node.
2. **Figures**: the 4 figures, each with a one-sentence caption.
3. **Comparison tables**: one per track (from `RESULTS_AUTO.md`). Add the official record time (H100) as a note.
4. **Method** (one paragraph): per step, eq. (13) minimizes a variance-floor term plus a truncation-bias term
   √(H/s − 1) (H = validation window) under the attention-compute budget, with tokens per step fixed. The solver output
   is merged into monotone piecewise-constant stages. Give both schedules (from `scripts/arms.sh`).
5. **Rules check** per track: every check from `analyze.py` with PASS/FAIL/N/A. State every failed, retried or
   diverged run.
6. **Limitations**: H200 not H100 (official records are timed on 8xH100; we report relative gains on identical
   hardware); FLOP count is an analytic matmul estimate that charges the full output head every step and ignores
   document boundaries (`scripts/flops_t*.py` docstrings), so state it as an estimate; Track 1 curve points come
   from separate untimed runs; the Track 1 warmup budget change (untimed).
7. **Environment**: GPU, driver, torch, CUDA runtime, dates (no host names).

Also write `$WORK/report/X_POST.md`: a draft post of at most 280 characters per part (a thread of 2-4 parts) with
the headline numbers, and which figure goes with which part. Write only claims that the tables support.

Finally, pack: `tar czf $WORK/seqlen_report.tgz -C $WORK report runs` and tell the user the path, the headline
numbers and the check results. If a track failed a check, say so plainly.

## 8. Known problems and fixes

| Symptom | Cause | Fix |
|---|---|---|
| `ABORT: need 8x H200` (exit 3) | node is not 8xH200 | request the right GRES / node; never override `REQUIRE_GPU` |
| `get_kernel` 401 / kernel download error | HF kernel namespace rejects anonymous calls | `setup_env.sh` pre-seeds the cache; check `$HF_HOME/hub/kernels--devenpzak--flash-attn3-12864` exists and `HF_HUB_OFFLINE=1` |
| `libcudart.so.13` not found | CUDA 13 runtime missing | rerun `setup_env.sh` (pip wheels) or set `CUDA_HOME` to a CUDA 13 toolkit |
| `cuda_bf16.h` not found (CE kernel) | `CUDA_HOME` wrong | `source $WORK/env.sh`; check `$CUDA_HOME/include/cuda_bf16.h` |
| NaN / strange loss in every arm | torch nightly | must be `2.10.0+cu128` stable |
| all arms ~35 % slow | driver < 580 | use a node with driver >= 580 |
| Track 2 stops at step ~4722, no final loss | train data exhausted | need 36 shards (`setup.sh`) |
| Track 2 warmup > 45 min | compile cache on network FS | `LOCAL_CACHE` on node-local disk; `RUN_TIMEOUT` default 120m is enough |
| `AssertionError: ... warmup ... budget` (Track 1 cand) | schedule needs more warmup steps | do not edit; report it |
| `t1_cv*` runs fail | intermediate validation path | try `VAL_LOSS_EVERY=100`; if it still fails, skip the curve arms and plot final points only (the left panel is then empty: say so in the caption) |
| out of disk | compile caches | clean `$LOCAL_CACHE` between tracks only, never during a track |
| job hits wall time | long campaign | resubmit with the same `--nodelist`; finished runs are skipped |
| `ABORT: driver ... < 580` | old driver | use another node with driver >= 580 |
| `CUDA error: a PTX JIT compilation failed` (CE kernel) | not a Hopper GPU (kernel is built for sm_90) | run only on H200/H100; on Hopper with driver >= 580 this does not occur |
| `re-creating incomplete tree` in setup | interrupted earlier setup | normal; setup re-applies the patches |
