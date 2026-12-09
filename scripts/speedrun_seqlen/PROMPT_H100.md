Paste the text below into Claude Code on the GPU server, started in the directory that holds this package
(`scripts/speedrun_seqlen` of the dynamic_seq_len repository).

---

You run an end-to-end experiment: compare our sequence-length (attention-window) schedule with the current
modded-nanogpt Track 1 record on one 8xH100 node, and write the final report with figures. The node is available
for at most 3.5 hours in total, so time is the main constraint. Everything you need is in this directory. First read
`RUNBOOK_H100.md` completely (it is the plan), then `RUNBOOK.md` Sections 0, 3, 7 and 8 (rules, setup details,
report content, troubleshooting).

Rules:
- Work autonomously from setup to the final report. Do not stop to ask me for confirmation. Log each decision in
  `$WORK/report/LOG.md` and continue. Ask me only for a blocker that you cannot solve after trying the fixes in
  RUNBOOK.md Section 8 (for example: no 8xH100 SXM node, no network for setup).
- Do the setup (`setup_env.sh`, `NSHARDS=10 setup.sh`) before the GPU window if a machine with internet can
  see `$WORK`; otherwise do it first on the GPU node and reduce `BUDGET_MIN` by the setup time.
- Use only one node with 8x H100 80GB HBM3. All runs of the comparison must run on that node.
- Start the campaign with `BUDGET_MIN` = minutes left in the window minus 15, and keep about 15 min at the end for
  the analysis and the report. Do not add rounds after the campaign stops, and do not stop it early because of
  the results.
- While the campaign runs, keep monitoring it (check every 5-10 min) and react to failures. Do not end the session
  before the report is done.
- Do not change the schedule, step counts, seeds or training code. All formal runs count.
- Do not push, open PRs or post anything. Do not put host names, user names or cluster paths in the report.

Steps: (1) find the 8xH100 node and pick `WORK` and `LOCAL_CACHE`; (2) setup; (3) start
`BUDGET_MIN=<n> bash scripts/campaign.sh t1h100`; (4) check the first run against RUNBOOK_H100.md Section 4;
(5) monitor to the end; (6) run `make_report.py t1` as RUNBOOK_H100.md Section 3 says, and open every figure;
(7) write `$WORK/report/REPORT.md` and `$WORK/report/X_POST.md` (RUNBOOK.md Section 7 with the changes in
RUNBOOK_H100.md Section 5), pack `$WORK/seqlen_report_h100.tgz`, and give me the path, the headline numbers
(time and loss of both arms, the gain in s and %, p-values, n) and the PASS/FAIL checks.
