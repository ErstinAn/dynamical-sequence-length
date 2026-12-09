# Sequence-length schedules on the modded-nanogpt speedrun: report

Status: updated 2026-12-06 with the divergence fix (Track 1) and the Track 2 repeat runs (node node B).
Writing rules: ASD-STE100 (short sentences, active voice, one instruction or fact per sentence).

## 1. Scope

We apply the sequence-length schedule method of `dynamic_seq_len/docs/paper/sequence_length_scheduling.pdf` (eq. 13) to two tracks:

- Track 1 (wall-clock): record #92 (ANVIL2), 1194 steps. The cost is FLOPs, C_F(s) = c1 s + c2 s^2.
- Track 3 (optimization, token efficiency): record #46, readout at step 2690. The cost is tokens, C_N(s) = s.

We keep all other record settings. We change only the schedule of the context length, and in some tests the batch size and the learning-rate multiplier that follows it.

## 2. Setup

| Item | Track 1 | Track 3 |
|---|---|---|
| Hardware | 1 node, 8x H200 (official records use 8x H100) | 1 node, 4 or 8x A100 |
| Context control | long attention window (short window = 0.46 x long, max 768) | training sequence length |
| H (validation context) | 2560 (long window at validation) | 1024 |
| Budget kept equal | steps, and FLOPs or tokens | steps, and tokens |
| Code | `variants/{ws,sln}` (development tree, not shipped) | `t3/code/{train_seq,train_sln}.py` (not shipped) |
| Solvers | `sched/opt_schedule.py`, `opt_sln_t1.py`, `opt_joint_t1.py` | `t3/opt_schedule_t3.py`, `t3/opt_sl_n.py` |

Model coefficients:

- FLOP cost of the track-1 model: c1 = 6 x 94.2M = 5.65e8 per token, c2 = 1.97e4 per token pair (long-window layers count at full window, short-window layers at 0.51 of the pairs). The ratio is c2/c1 = 3.5e-5. Attention is 9 % of the cost at s = 2560.
- Gradient statistics. We measured X(s) with the eq. (8) estimator and ||e_s||^2 with the eq. (30) estimator. The model is the track-3 GPT at steps 1000 and 2000 (`calib/xs_step*.json`; R = 16 groups, n = 16 sequences).

| s | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| X(s)·s, step 1000 | 913 | 813 | 770 | 756 | 754 |
| X(s)·s, step 2000 | 1617 | 1359 | 1267 | 1219 | 1170 |
| ||e_s|| / sqrt(H/s - 1), step 1000 | 0.027 | 0.027 | 0.026 | 0.019 | – |

X(s)·s does not increase with s. Thus the variance floor is v0 ≈ 0 (a free fit gives v0 < 0, X ≈ 755 s^-1.07). The truncation bias follows the model δ_H(s) = γ sqrt(H/s - 1) with γ ≈ 0.027.

## 3. Track 1 results (8x H200, 1194 steps unless stated)

| Schedule | Batch | n | Mean val loss | Mean time (s) | Result |
|---|---|---|---|---|---|
| Record #92 (baseline) | record | 10 | 3.2759 | 37.8 (median) | reference |
| Window schedule from eq. (13), fixed tokens per step, ρ = 0.003 | record | 6 | 3.2722 | 37.65 | -0.0040 loss |
| Same, 1164 steps | record | 4 | 3.2779 | 36.64 | -0.0048 vs baseline at 1164 (3.2827, 36.81 s) |
| Same, 1175 steps (record candidate) | record | 20 | 3.2830 (19 runs: 3.2761) | 37.01 | -0.78 s (-2.1 %) vs paired baseline 37.79 s |
| Long window 2560 from 57 / 70 / 82 / 90 % of steps | record | 4 / 8 / 4 / 2 | 3.2721 / 3.2731 / 3.2735 / 3.2730 | 37.9–38.1 | -0.003 loss |
| SL-N, tokens matched, fixed sequence count | changed | 2 | 3.2810 | 39.3 | worse |
| Joint batch + length, FLOP budget (App. G.3), measured X(s) | changed | 2 | 3.373 | 36.2 | much worse |
| Window 2560 for all steps | record | 2 | 3.2800 | 38.2 | worse |

Note on the candidate: 19 of 20 runs give a mean of 3.2761 (sd 0.0011). One run diverged to 3.4150. The rules do not let us remove a run. With the divergent run, the mean is 3.2830, and the p < 0.01 test fails. Without it, t = 15. The divergence rate is approximately 5 %. Before a submission, this rate must go to zero. The paired baseline (8 runs, same batch of jobs) gives 3.2755 at 37.79 s.

Divergence fix (2026-12-04, node node B, fixed seeds 1-20):

| Schedule | Steps | n | Diverged | Mean val loss | sd | Mean time (s) |
|---|---|---|---|---|---|---|
| Record #92, same node | 1194 | 4 | 0 | 3.2759 | 0.0021 | 38.09 |
| Candidate with ramp 9 -> 13 -> 20 | 1175 | 20 | 0 | 3.2764 | 0.0016 | 37.27 |

- Probable cause: the candidate jumped the long window from 9 to 20 blocks (x2.2) at 0.82 T, together with a short-window jump 4 -> 6 and a large YaRN rescale. All other schedules jump by x1.54 or less, and none diverged (0/34).
- Fix: one intermediate stage (13 blocks from 0.8015 T). Window schedule: [[0,1,3],[0.268,2,4],[0.4338,2,5],[0.6189,3,7],[0.7596,4,9],[0.8015,6,13],[0.8191,6,20]], 1103 + 52 + 20 = 1175 steps.
- Result: 0 of 20 runs diverged. t = 10 for mean < 3.28 (p << 0.01). The run is 0.82 s (2.2 %) faster than the record on the same node.
- Limit: 0/20 against 1/20 is not a statistically significant difference. The cause is probable, not proven. The divergent run had a random seed and no loss trace.

Observations:

1. The window schedule from eq. (13) with fixed tokens per step gives a lower loss at the same steps and the same time. The gain is 0.004–0.005. This is approximately 20 steps, or 0.8 s.
2. A longer window in the low-learning-rate tail gives most of the gain. A shorter window in the middle stages costs nothing and saves 0.2 s.
3. A full window from step 0 is worse. Thus the window warmup of the record is necessary.
4. Each schedule that changes the batch size is worse. The record batch schedule (8 → 16 → 24 → 20 → 8 units) is well tuned. The bound prefers a large batch in the last stages (Γ_{t+1} → ε). The record tail machinery (tail averaging, embedding split, batch-8 extension) does not accept this. One large extension batch (48 units) alone costs +0.07 loss.

## 4a. Track 2 results (GPT-2 medium, record 2025-12-31, 8x H200, 1 run per arm unless stated)

Setup: 16 layers, dim 1024, 4700 + 40 steps, batch 131K -> 524K tokens, windows 3 -> 23 blocks, validation window H = 27 blocks (3456). Target 2.92. We use the same eq. (13) solver as in Track 1, with fixed tokens per step. Code: `variants/m2base`, solver `sched/opt_schedule_t2.py`.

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

First runs (node node A, 1 run per arm unless stated):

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
4. This agrees with Track 1: the gain comes from a long window (equal to the validation window) late in training, and from short windows in the early stages.
5. Each arm has only 1 run. The two baseline runs differ by 0.0002. The gain needs more seeds before a claim.

Problems that we solved:

- Compilation with the shared network cache was very slow (5-18 min for each new shape). A node-local cache fixed this.
- The first run stopped at step 4722: 24 train shards were not sufficient. We use 36 shards. Track 1 uses fewer than 24, so its data is unchanged.
- The warmup compiled only window transitions. We added batch and MTP transitions, so new schedules do not compile in timed steps. The record warmup steps are unchanged.

## 4. Track 3 results (A100, readout at step 2690, val_ema)

| Schedule | Tokens per step | n | val_ema @2690 | Δ vs baseline |
|---|---|---|---|---|
| Record #46, s = 1024 | fixed | 3 | 3.2790 | – |
| 512 for the first 300 steps | fixed | 2 | 3.2809 | +0.002 |
| 512 until step 960 | fixed | 2 | 3.2820 | +0.003 |
| 256/512 until step 1812 | fixed | 2 | 3.2883 | +0.009 |
| 128/256/512 until step 2291 | fixed | 2 | 3.3043 | +0.025 |
| SL-N, 896 → 1024 → 1536 → 2048 (tokens matched) | varies | 2 | 3.2801 | +0.001 |
| SL-N, same, up to 4096 | varies | 2 | 3.2836 | +0.005 |
| SL-N, 768 → 896 → 1024 → 1536 → 2048 | varies | 2 | 3.2805 | +0.002 |

No schedule is better than the constant length. A short phase gives a permanent loss increase. The increase is proportional to the length of the short phase.

## 5. Why the optimal Track-3 schedule is trivial (s_t = H)

Start from eq. (13) with X(s) = v0 + v1/s. Write A_t = η_t^2 / (2 Γ_{t+1}) and b_t = κ η_t / Γ_t.

### 5.1 Fixed tokens per step (the track-3 rule: m = 524288 tokens per step)

The sequence count is n = m / s. The variance term of step t is

    A_t X(s) / n = (A_t / m) (v0 s + v1).

The term v1 does not depend on s. Shorter sequences give more sequences per step, but each sequence has proportionally more variance. The two effects cancel. Only the floor term (A_t v0 / m) s depends on s, and it increases with s. The truncation term b_t φ_H(s) decreases with s. Thus the per-step problem is

    min_s  f_t(s) = (A_t v0 / m) s + b_t sqrt(H/s - 1).

At s = H, f_t(H) = A_t v0 H / m. A length s < H is better only if

    (A_t v0 / m)(H - s) > b_t sqrt(H/s - 1).

Divide by (H - s) and use sqrt(H/s - 1) / (H - s) = 1 / sqrt(s (H - s)). The right side has its minimum 2/H at s = H/2. Thus a length s < H can be optimal only if

    v0 > (2 m / H) · (b_t / A_t) = (4 κ m / H) · Γ_{t+1} / (η_t Γ_t) ≈ 4 κ m / (η_t H).        (*)

Condition (*) needs a variance floor v0 that is large compared with the bias scale κ. It is easiest to satisfy when η_t is large (early training). If v0 = 0, condition (*) is false for every κ > 0. Then s_t = H at each step. This is the trivial solution.

The measurement gives v0 ≈ 0 (Section 2). X(s)·s is 756 at s = 512 and 754 at s = 1024. A floor would make X(s)·s increase with s. It decreases. Thus condition (*) is false at every step, and the optimum is s_t = 1024 for all t. The measured bias is not zero (γ ≈ 0.027), so each step with s < H only adds error. The experiments agree: each short phase increases the final loss, and the increase grows with the length of the phase.

Compare with the paper setting (Llama, FineWeb-Edu, H = 16384). There the illustrative floor gives v1/v0 = 1127 tokens. This is much shorter than H. Then (*) is true for large η_t, and the optimal schedule starts short. In our setting the crossover length v1/v0 is larger than H = 1024 (we measure no floor up to 1024). Two causes are probable. First, H is 16 times shorter. Second, the FineWeb windows are random crops of a token stream, so tokens in one window are close to independent at this scale.

### 5.2 Joint batch and length (Section 3.2)

With the batch size free under the token budget, the optimal batch eliminates n (eq. 23). The reduced objective is 2 sqrt(λ A_t X(s) s) + b_t φ_H(s). Here X(s) s = v0 s + v1. If v0 = 0, X(s) s = v1 is a constant. Only the truncation term is left, and s = H is optimal (this is eq. 27). If v0 > 0, X(s) s increases with s, and a shorter s can be optimal. The same measurement (v0 ≈ 0) gives the trivial solution again. Track 3 also fixes the batch size, so this case is only a check.

### 5.3 Fixed sequence count, tokens matched over the run (SL-N)

With n fixed, the floor term (v0/2) Σ η_t^2/(n Γ_{t+1}) does not depend on s (paper, Section 3.1). The v1 term then prefers longer sequences late in training, where η_t^2/Γ_{t+1} is large. The solution is not trivial (Section 4: about 896 early, 1536–4096 in the last 25–65 steps). But the gain in the bound is small, because the steps that change are few. The measured change is within noise (+0.001 ± 0.001).

### 5.4 Summary

The schedule can help only if a variance floor exists (condition (*)), or if a compute cost penalizes long sequences (Track 1, c2 > 0). Track 3 counts tokens, not FLOPs, so c2 has no effect. The measured floor is zero. Thus the constant length H is the optimum for the track-3 record. To get a gain in Track 3, a setup must have v1/v0 < H. A longer validation context or data with longer correlated documents can give this.

## 6. Rules and open items

- Track 1 rules permit changes to sequence length, batch size and attention structure. The token streams are unchanged. The candidate keeps the record batch and token stream. It changes only the window schedule and the step count (1175 instead of 1194).
- The untimed warmup budget changes from 40 to 48 steps, because the schedule has more window stages. Warmup is not timed.
- Track 3 rules fix batch size, architecture and data. A change of the training sequence length at a fixed token batch can be read as a change of the batch definition. The record #46 README lists "sequence length (1024)" as fixed. We found no gain, so we make no submission.
- Track 3 work stopped on 2026-12-02 (user decision), after the negative result of Section 4.
- Track 2 rules are the same as Track 1 (target 2.92). The best Track-2 schedule keeps the record batch and token stream. It changes only the window schedule and lets the window reach the validation window (27 blocks).
- Open: official timing on 8x H100 (we have only H200). Track 1: the ramp candidate is ready for H100 timing. Track 2: 3-4 more candidate runs for p < 0.01.
