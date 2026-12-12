# Sequence-length (attention-window) scheduling on the modded-nanogpt Track 2 speedrun

This package applies the sequence-length scheduling rules of "Sequence-Length Scheduling"
(`docs/sequence_length_scheduling.pdf`) to Track 2 (GPT-2 medium, target val loss 2.92) of
https://github.com/KellerJordan/modded-nanogpt. It measures two schedules against the current record (2025-12-31,
PR #188, 17.35 min) and a step cut of it on 8xH100 nodes (8 rounds, one node and one seed per round, rounds in
parallel on up to 8 nodes), from an empty cluster to a pushed report with figures.
Track 1 (GPT-2 small) lives in a separate package.

- `PROMPT.md`: the prompt to give a Claude Code session on the GPU server. It runs everything end to end.
- `RUNBOOK.md`: the plan (question, arms, schedules, design, steps, checks, report, delivery, troubleshooting).
- `docs/DEV_REPORT.md`: method and development results (8xH200); `docs/PR_GUIDE.md`: how to turn results into an
  upstream PR.

| Arm | Steps | Attention-window schedule |
|---|---|---|
| `t2x_base` | 4740 | record |
| `t2x_A` | 4740 | A: ρ-based compute-optimal rule (eq. 13, ρ = 3e-3), `sched/opt_schedule_t2.py` |
| `t2x_B` | 4740 | B: normalized minimax rule (Sec. 3.1, no ρ), same attention budget as A, `sched/opt_minimax_t2.py` |
| `t2x_cut` | 4640 | record cut to the time of A and B (control) |

| Path | Content |
|---|---|
| `track2/train_gpt_record.py` | Track 2 record code, as embedded in its log |
| `track2/train_gpt.py` | record + env-selectable window schedule (`WS_SCHEDULE`, `WS_EXT_LAST`, `NUM_SCHED`), optional `TRAIN_SEED`, pinned FA3 kernel (`changes_vs_record.diff`) |
| `sched/opt_schedule_t2.py`, `opt_minimax_t2.py` | the two solvers; `schedules_t2_rho.json` (ρ scan), `schedules_t2.json` (A, B, budgets, bounds) |
| `scripts/setup_env.sh`, `setup.sh` | environment (torch 2.10.0+cu128, CUDA 13 runtime, FA3 kernel) and code + data (36 shards) |
| `scripts/arms.sh`, `run_arm.sh`, `run_interleaved.sh`, `run_round.sh`, `campaign.sh`, `slurm_round.sbatch` | experiment arms, one round per node, the fixed run plan |
| `scripts/analyze.py`, `report_t2x.py`, `flops_t2.py`, `deliver.sh` | statistics and checks, figures and tables, FLOP counts, delivery |
| `results/h200_dev_runs_t2.csv` | earlier development runs (8xH200) |

Quick start (see RUNBOOK.md for the details):

    export WORK=/shared/fs/workdir                     # seen by all compute nodes
    bash scripts/setup_env.sh && bash scripts/setup.sh
    # one job per round K = 1..8, each on one exclusive 8xH100 node (~2 h), LOCAL_CACHE on node-local disk:
    #   bash scripts/campaign.sh round K >> $WORK/campaign_t2x_rK.log 2>&1      (template: scripts/slurm_round.sbatch)
    # (single-node fallback: bash scripts/campaign.sh t2x, ~12 h)
    source $WORK/env.sh && WORK=$WORK python scripts/report_t2x.py
    WORK=$WORK bash scripts/deliver.sh --push          # after writing $WORK/report/REPORT_T2X.md

Recompute the schedules (CPU, numpy only; the minimax scan takes ~2 min):

    cd sched && python opt_schedule_t2.py schedules_t2_rho.json && python opt_minimax_t2.py schedules_t2.json
