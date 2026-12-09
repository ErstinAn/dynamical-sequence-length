Paste the text below into Claude Code on the GPU server, started in the directory that holds this package
(`scripts/speedrun_seqlen` of the dynamic_seq_len repository).

---

You run an end-to-end experiment on this server: compare our sequence-length (attention-window) schedules with the
current modded-nanogpt speedrun records on 8xH200, for Track 1 and Track 2, and write the final report with figures.
Everything you need is in this directory. First read `RUNBOOK.md` completely, then `README.md`; read
`docs/DEV_REPORT.md` Sections 3 and 4a for background.

Rules:
- Work autonomously from setup to the final report. Do not stop to ask me for confirmation. Log each decision in
  `$WORK/report/LOG.md` and continue. Ask me only for a blocker that you cannot solve after trying the fixes in
  RUNBOOK Section 8 (for example: no 8xH200 node, no Slurm account/partition you can use, no network for setup).
- Use only nodes with 8x H200. Each track's comparison must run on a single node (pin it with --nodelist). If two
  nodes are free, run Track 1 and Track 2 in parallel on two nodes.
- While jobs are pending or running, keep monitoring them (check every 5-15 min) and react to failures. Do not end
  the session before the report is done.
- Do not change the schedules, step counts, seeds or training code. All formal runs count.
- Do not push, open PRs or post anything.

Steps: (1) find the H200 partition/account/GRES and pick WORK (shared, ~30 GB) and LOCAL_CACHE (node-local);
(2) `scripts/setup_env.sh`, `scripts/setup.sh`; (3) fill `scripts/slurm_campaign.sbatch` and submit
`campaign.sh t1` and `campaign.sh t2`; (4) check the Track 1 smoke runs against RUNBOOK Section 4; (5) monitor to
the end (the sample sizes are fixed; do not add rounds); (6) run `analyze.py` and `make_report.py`, inspect
every figure; (7) write `$WORK/report/REPORT.md` and `$WORK/report/X_POST.md` as RUNBOOK Section 7 says, pack
`$WORK/seqlen_report.tgz`, and give me the path, the headline numbers per track and the PASS/FAIL checks.
