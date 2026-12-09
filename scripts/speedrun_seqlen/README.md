# Sequence-length (attention-window) scheduling on the modded-nanogpt speedrun

This package applies the compute-optimal sequence-length rule (eq. 13 of "Sequence-Length Scheduling") to
Track 1 (GPT-2 small) and Track 2 (GPT-2 medium) of https://github.com/KellerJordan/modded-nanogpt, and measures it
against the current records on 8xH200, from an empty machine to a report with figures.

- `PROMPT.md`: the prompt to give a Claude Code session on the GPU server. It runs everything end to end.
- `PROMPT_H100.md` + `RUNBOOK_H100.md`: the short variant for one 8xH100 node and a <= 3.5 h window (Track 1 only,
  clock-budgeted plan: `campaign.sh t1h100`).
- `RUNBOOK.md`: the full procedure (setup, runs, monitoring, analysis, report, troubleshooting).
- `docs/DEV_REPORT.md`: method and development results; `docs/PR_GUIDE.md`: how to turn results into upstream PRs.

| Path | Content |
|---|---|
| `patches/track1_window_schedule.patch` | Track 1 change vs upstream `4ea6b93` (record #92): env-selectable window schedule (4 files) |
| `patches/track1_val_every.patch` | `VAL_LOSS_EVERY` env, only for the untimed loss-curve runs |
| `track2/train_gpt.py` | Track 2 record (2025-12-31) + env-selectable window schedule (`changes_vs_record.diff`) |
| `scripts/setup_env.sh`, `setup.sh` | environment (torch 2.10.0+cu128, CUDA 13 runtime, FA3 kernel) and code + data |
| `scripts/arms.sh`, `run_arm.sh`, `run_interleaved.sh`, `campaign.sh` | experiment arms and the run plan |
| `scripts/analyze.py`, `make_report.py`, `flops_t1.py`, `flops_t2.py` | statistics, figures, tables, FLOP counts |
| `sched/` | eq. (13) solvers that produced the schedules |
| `results/h200_dev_runs.csv` | earlier development runs (8xH200) |

Quick start (see RUNBOOK.md for the details):

    export WORK=/path/to/workdir LOCAL_CACHE=/node/local/cache
    bash scripts/setup_env.sh && bash scripts/setup.sh
    bash scripts/campaign.sh t1      # on one 8xH200 node
    bash scripts/campaign.sh t2      # on one 8xH200 node (same or another)
    source $WORK/env.sh && WORK=$WORK python scripts/make_report.py t1 t2
