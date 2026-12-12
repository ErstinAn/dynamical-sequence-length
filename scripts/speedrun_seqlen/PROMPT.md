Paste the text below into Claude Code on the GPU cluster's login node (any directory). The package is
`scripts/speedrun_seqlen` of the dynamic_seq_len repository.

---

Run an experiment end to end on this cluster: explore the cluster, pull the code, set up, submit the jobs, write the
report, push the report.

1. Get the code (if you already have a clone, `git pull` it instead):
   git clone https://github.com/ErstinAn/dynamical-sequence-length.git
   cd dynamical-sequence-length/scripts/speedrun_seqlen
   (If the clone needs authentication, use `gh auth login` or an SSH key; ask me only if you cannot get access.
   You need write access for the final push.)

2. Read `RUNBOOK.md` completely (it is the plan). Read `docs/DEV_REPORT.md` for background. The task: compare the
   modded-nanogpt Track 2 (GPT-2 medium) record with two attention-window schedules (A: ρ-based, B: minimax) and a
   step-cut control of the record. 8 rounds of 4 runs (32 runs). Round K uses `TRAIN_SEED=K` for all four runs and
   runs completely on one exclusive 8xH100 node, as one job. Spread the 8 rounds over up to 8 nodes in parallel
   (about 2 h per round).

3. You find out yourself how to submit jobs here. Look at the cluster first (read-only): the scheduler (Slurm, PBS,
   LSF, ...), the partitions / queues with 8x H100 80GB HBM3 (SXM) nodes, the GPU resource name, your account / QoS,
   the wall-time and job limits, a file system shared by the login node and the compute nodes (for `$WORK`), and a
   node-local disk (for `LOCAL_CACHE`). RUNBOOK.md Section 4 lists the commands. Write what you find in
   `$WORK/report/LOG_T2X.md` (never in the report: no host names, user names, account names or cluster paths).

Rules:
- Work autonomously from start to the pushed report. Do not stop to ask me for confirmation. Log each decision in
  `$WORK/report/LOG_T2X.md` and continue. Ask me only for a blocker that you cannot solve after trying the fixes in
  RUNBOOK.md Section 9 (for example: no 8xH100 SXM nodes, no shared file system, no network, no write access).
- Run setup once (`setup_env.sh`, `setup.sh`), then submit one job per round K = 1..8. Each job takes one whole node
  (8 GPUs, exclusive, wall time ≥ 3 h) and runs only `bash scripts/campaign.sh round K` (Slurm template:
  `scripts/slurm_round.sbatch`). Use only nodes with 8x H100 80GB HBM3 and driver >= 580, all the same type.
- Never split a round across nodes. If a job fails, resubmit the same round (`run_round.sh` reruns the whole round
  on a new node and keeps the old logs). If fewer than 8 nodes are free, let the jobs queue.
- Do not change schedules, seeds, step counts or training code. Do not add or drop rounds. All formal runs count.
- While jobs are pending or running, check them every 10-20 min and react to failures. Do not end the session
  before the report is pushed.
- Push only with `scripts/deliver.sh --push` (it commits only `reports/h100/<date>_t2x/`). Do not open PRs or post
  anything.

At the end (all 8 rounds finished): run `report_t2x.py`, open every figure, write `$WORK/report/REPORT_T2X.md` as
RUNBOOK.md Section 7 says, run `WORK=$WORK bash scripts/deliver.sh --push` (check that it prints `full logs: 32`), and
give me the pushed commit (or branch), the number of nodes used, the per-arm mean loss and time, A and B vs record
(time paired by round, p), A and B vs the step cut (loss difference, p, seconds ahead of the step-cut line), B − A
(loss, time, p), and the PASS/FAIL checks.
