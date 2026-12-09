# RUNBOOK_H100: Track 1 only, one 8xH100 node, at most 3.5 hours in total

Audience: a Claude Code session that has one 8xH100 (SXM, 80 GB HBM3) node for at most 3.5 hours. This is a short
version of `RUNBOOK.md`. It changes the plan, not the method. Where this file is silent, `RUNBOOK.md` applies
(rules in Section 0, setup details in Section 3, report in Section 7, troubleshooting in Section 8).
Only Track 1 runs.

## 1. Why the plan is smaller

One Track 1 run trains for about 40 s, but its wall time is about 6 min (record, cut) or 7.5 min (ours). Almost all
of the time is torch.compile, kernel warmup and CUDA-graph capture; the compile cache does not remove it. The first
run on a fresh cache takes 1-2 min more. The full plan in `RUNBOOK.md` (about 45 runs) takes 5-6 h. So in 3.5 hours:

| Phase | Wall time | Notes |
|---|---|---|
| Setup: venv, CUDA 13 wheels, FA3, code, 10 data shards | 10-15 min | **do it before the window** if a login/CPU node with internet can see `$WORK` |
| Rounds 1-6: record, ours, step-cut control (order rotates) | about 2 h | 18 timed runs; always run |
| Loss-curve runs (`t1_cvcand`, `t1_cvbase`, one each) | about 14 min | only if >= 16 min of budget remain |
| Rounds 7, 8, ...: more record/ours pairs | about 14 min per round | only while >= 15 min of budget remain |
| Analysis, figures, report | about 15 min | |

With `BUDGET_MIN=180` (setup inside the window): n = 9 for record and ours, n = 6 for the cut control, both curve
runs. With setup before the window, `BUDGET_MIN=195`: about one more round.

Compared with the full plan: the separate smoke runs are dropped (run r1 is the smoke check, Section 4); the cut
control has 6 runs instead of 12; record/ours have about 9 instead of 12; one curve run per arm instead of 3.

The stop rule uses only the clock (`BUDGET_MIN`), never the results. Do not add rounds after you look at the
results. The minimum plan is 6 runs per arm (record, ours, cut).

## 2. Expected values on 8xH100

| Arm | Loss | Train time |
|---|---|---|
| t1_base (record #92) | about 3.276 | about 39-40 s (official: 0.665 min = 39.9 s) |
| t1_cand (ours) | about 3.276 | about 0.6-0.8 s (1.6-2.1 %) less than t1_base on the same node |

On 8xH200 we measured 37.9-38.1 s (record) vs 37.27 s (ours), loss sd about 0.0015 per run.

## 3. Steps

```bash
cd <this package>
export WORK=/path/to/workdir            # ~15 GB for Track 1 only; visible to the GPU node
export LOCAL_CACHE=/node/local/disk/seqlen-cache   # node-local (e.g. /tmp/$USER-seqlen-cache)
# (a) setup -- before the window if possible (needs internet; no GPU needed)
bash scripts/setup_env.sh
NSHARDS=10 bash scripts/setup.sh        # Track 1 reads < 5 shards; 10 is enough
# (b) on the 8xH100 node, inside the window (<= 3.5 h)
source $WORK/env.sh
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.device_count())"   # H100 80GB HBM3, 8
BUDGET_MIN=180 bash scripts/campaign.sh t1h100 2>&1 | tee -a $WORK/campaign_t1h100.log
# (c) report
SEQLEN_PLAN="t1_base:6,t1_cand:6,t1_cut:6" WORK=$WORK python scripts/make_report.py t1
```

- `BUDGET_MIN` is the campaign budget in minutes from its start (default 180). Set it to
  `minutes left in the window - 15` (analysis and report time). If setup ran inside the window, subtract that too.
- The campaign checks for exactly 8 GPUs named `H100 80GB HBM3` and driver >= 580 before every run (exit 3 if not).
  H100 PCIe/NVL nodes are not valid for this comparison.
- If the node uses Slurm: one job, `--nodes=1 --gres=gpu:<h100-name>:8 --exclusive --time=<window>`, running the
  (b) lines (template: `scripts/slurm_campaign.sbatch`, replace `t1` by `t1h100` and add `BUDGET_MIN`).
- Restart after a crash: run the same command with `BUDGET_MIN` = the minutes that are left. Finished runs are skipped.
  Do not restart on another node: all runs of the table must come from one node.

## 4. First-run check (after about 10 min)

When `$WORK/runs/t1_base_r1.out` finishes: `grep -E "^gpu=|val_loss" $WORK/runs/t1_base_r1.out`.
Expect `gpu=NVIDIA H100 80GB HBM3 x8`, driver >= 580, final val_loss about 3.276, train_time about 39-40 s.
If train_time is > 45 s, check the driver and that no other process uses the GPUs (`nvidia-smi`), log it in
`$WORK/report/LOG.md`, and continue.

## 5. Report (changes to RUNBOOK.md Section 7)

- Hardware is 8xH100 SXM, the official record hardware. So the time column compares directly with the official
  record time (39.9 s); still use our same-node re-run of the record as the baseline for the gain.
- State the sample sizes (n per arm) and the clock-based stop rule. The `t1_cut` control (record cut to 1175
  steps, same steps as ours) is new in this run: report `cand_loss_below_cut` and the cand-vs-cut p-value.
- Limitations: small n; curve points come from one untimed run per arm (or are absent if the budget ran out; the
  figure then shows final points only, say so in the caption); FLOP count is an analytic estimate; the Track 1
  warmup budget change (40 to 48 steps, untimed).
- Pack: `tar czf $WORK/seqlen_report_h100.tgz -C $WORK report runs campaign_t1h100.log`.
