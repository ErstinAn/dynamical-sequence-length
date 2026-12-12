# Sequence-length (attention-window) schedules on the modded-nanogpt Track 2 speedrun: development report

Status: 2026-12-12. Track 2 only (Track 1 has its own package). Writing rules: ASD-STE100 (short sentences, active
voice, one fact per sentence).

## 1. Scope

We apply the sequence-length schedule method of `docs/sequence_length_scheduling.pdf` to Track 2 (GPT-2 medium,
target val loss 2.92) of https://github.com/KellerJordan/modded-nanogpt. Baseline: the current record, "Bulk transfer
short track features", 2025-12-31, PR #188, 4700 + 40 steps, 17.35 min on 8xH100. The cost is wall-clock time. We
keep all record settings and change only the attention-window schedule (the window plays the role of the sequence
length; tokens per step stay fixed).

## 2. Setup

| Item | Value |
|---|---|
| Model | 16 layers, dim 1024, 8 heads of 128; long windows on layers 0, 4, 11, 15, short windows (min(11, long // 2)) on the other 12 |
| Steps | 4700 scheduled + 40 extension = 4740 |
| Tokens per step | 131072, 262144, 393216, then 524288 (12 equal fractions); 524288 in the extension |
| Record windows | long 3, 7, 11, 13, 15, 17, 19, 21, 23, 23, 23, 23 blocks (twelfths), 23 in the extension |
| H (validation context) | 27 blocks = 3456 tokens (`ws_validate_post_yarn_ext`) |
| Budget kept equal | steps, tokens; attention compute at most the record's |
| Solvers | `sched/opt_schedule_t2.py` (ρ-based eq. 13, schedule A), `sched/opt_minimax_t2.py` (normalized minimax, schedule B) |

FLOP cost (`scripts/flops_t2.py`): dense 6 × 252.8M per token; attention 12 × 1024 per query-key pair and layer.
The ratio c2/c1 per long-window token is 8.1e-5 (4 long layers + 12 short layers at about half the window).
Attention is 12.5 % of the record's training FLOPs.

## 3. Development results (GPT-2 medium, record 2025-12-31, 8x H200, 1 run per arm unless stated)

Setup: 16 layers, dim 1024, 4700 + 40 steps, batch 131K -> 524K tokens, windows 3 -> 23 blocks, validation window H = 27 blocks (3456). Target 2.92. We use the same eq. (13) solver as in Track 1, with fixed tokens per step. Code: `track2/train_gpt.py` (same code as `variants/m2base` of the development tree), solver `sched/opt_schedule_t2.py`.

Repeat runs (2026-12-04, node node B; times are not comparable with the table below, which used node node A):

| Schedule | Steps | n | Val loss (mean) | sd | Time (s) |
|---|---|---|---|---|---|
| Record | 4740 | 1 | 2.9171 | – | 1002.1 |
| Record, step cut | 4690 | 2 | 2.9187 | 0.0012 | 991.1 |
| eq. (13), ρ = 3e-3, window 27 | 4740 | 4 | 2.9192 | 0.0006 | 981.4 |
| Same, step cut | 4690 | 2 | 2.9206 | 0.0008 | 970.5 |

- The candidate is 21 s (2.1 %) faster than the record on the same node. Its loss is 0.0005 higher than the record step cut, which is 10 s slower. Thus the candidate is ahead of the step cut by approximately 5-10 s. The step-cut runs are noisy (sd 0.0012), so this margin is uncertain.
- All 5 candidate runs (both nodes) give a mean of 2.9191, sd 0.0006. The one-sided test gives p ≈ 0.014. This is not below 0.01. Approximately 8 runs at this mean would pass.
- The candidate has no loss buffer for a step cut: at 4690 steps the mean is 2.9206 > 2.92.

First runs (node A, 1 run per arm unless stated):

| Schedule | Max train window | Val loss | Time (s) | Δ loss | Δ time |
|---|---|---|---|---|---|
| Record (n = 2) | 23 | 2.9176 | 995.3 | – | – |
| Record, 4600 + 40 steps (step cut) | 23 | 2.9197 | 974.2 | +0.0021 | -21.1 |
| eq. (13), ρ = 1e-3 | 23 | 2.9180 | 990.6 | +0.0004 | -4.7 |
| eq. (13), ρ = 3e-3 | 23 | 2.9200 | 972.3 | +0.0024 | -23.0 |
| eq. (13), ρ = 1e-3 | 27 | 2.9169 | 992.5 | -0.0007 | -2.8 |
| eq. (13), ρ = 3e-3 | 27 | 2.9186 | 973.3 | +0.0010 | -22.0 |
| Record, window 27 from 75 % of steps | 27 | 2.9173 | 995.2 | -0.0003 | -0.1 |

Observations:

1. The step cut gives +1.0e-4 loss per second saved. Use this as the reference line.
2. With the window limited to 23, the eq. (13) schedules are on the reference line. They give no gain.
3. With the window up to H = 27 in the low-learning-rate tail, both eq. (13) schedules are below the reference line. At ρ = 3e-3, the loss is 0.0012 lower than the step cut at equal time. This is approximately 12 s (1.2 %).
4. This agrees with Track 1 (GPT-2 small, separate package): the gain comes from a long window (equal to the validation window) late in training, and from short windows in the early stages.
5. Each arm has only 1 run. The two baseline runs differ by 0.0002. The gain needs more seeds before a claim.

Problems that we solved:

- Compilation with the shared network cache was very slow (5-18 min for each new shape). A node-local cache fixed this.
- The first run stopped at step 4722: 24 train shards were not sufficient. We use 36 shards. 
- The warmup compiled only window transitions. We added batch and MTP transitions, so new schedules do not compile in timed steps. The record warmup steps are unchanged.

## 4. Schedules for the formal experiment (T2X)

| | A (ρ-based, ρ = 3e-3) | B (normalized minimax, Sec. 3.1) |
|---|---|---|
| Long windows (blocks) | 3, 4, 5, 6, 7, 8, 11, 27 | 3, 4, 6, 8, 11, 15, 22, 27 |
| First step of each stage | 0, 784, 1175, 2541, 3017, 3340, 3739, 4113 | 0, 1692, 2367, 2937, 3408, 3792, 4097, 4330 |
| Attention budget / record | 0.509 | 0.508 |
| Training FLOPs / record | 0.939 | 0.940 |
| $\widehat{R}_B$ (record 0.295) | 0.193 | 0.188 |

B uses A's attention budget, so A and B differ only in where the windows go. B keeps the shortest window longer
(to step 1692) and reaches H later (step 4330, 9 % of the steps at H vs 13 % for A), with smaller jumps (largest
×1.5) than A (11 → 27, ×2.45). RUNBOOK.md Section 1 has the derivation; the solver docstrings have the details.

## 5. Open items

- Official timing on 8xH100: experiment T2X (RUNBOOK.md) runs record, A, B and the step cut, 8 rounds (round K =
  `TRAIN_SEED` K = one node; up to 8 nodes in parallel; time compared within a round).
- A at n = 5 gives p ≈ 0.014 for loss < 2.92; n = 8 at the same mean and sd gives p < 0.01.
- The record's FA3 loader (`varunneal/flash-attention-3`) is replaced by the pinned kernel of the Track 1 record
  (`devenpzak/flash-attn3-12864`, same API) for offline nodes. The baseline runs use the same loader.
- The upstream `train_gpt_medium.py` at master differs from the code in the record log (the validation loss path);
  a PR must start from the record log code (`track2/train_gpt_record.py`). See `docs/PR_GUIDE.md`.
