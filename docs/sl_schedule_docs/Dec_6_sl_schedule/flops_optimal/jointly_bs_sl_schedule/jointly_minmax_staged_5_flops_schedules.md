# Joint batch + sequence-length minimax schedules under a FLOPs budget (5 stages)

Each stage is `[start, end)` in zero-based optimizer updates with one sequence length and one global batch (sequences per update). Computed with `scheduler_compute/minimax_schedule.py --mode joint --c1 C1 --c2 C2 --T 19200 <LR args> --H 16384 --s-lo 1024 --ref-len 4096 --ref-batch 256 --n-min 64 --batch-multiple 64 --K 5 --qs 32` (the unchanged joint method of `docs/minimax_schedule_guide.md`: length and batch share the 5 stage boundaries; batches are multiples of 64, at least 64, with no upper bound). LR args: const `--const-lr`; linear `--warmup 960 --decay-ratio 0.95`; WSD `--warmup 960 --decay-ratio 0.2`. Solver outputs: `run_json/`. Specifications: `optimal_sl_schedule_{dense,moe}_val_aligned/`.

Budget: `F = 19200 * 256 * C(4096)`, the same as the fixed-batch FLOPs specifications (`../fixed_bs_sl_schedule/`). Micro-batch `m` per GPU: the largest integer `m` that divides `batch / 8` with `m * s` at most 53,248 (dense) or 106,496 (MoE) tokens; `m` need not be a power of 2; `A = batch / (8 m)`.

![schedules](jointly_minmax_staged_5_flops_schedules.png)

## Llama3-1B (`c1 = 7414710272`, `c2 = 229376`, `F = 168,192,953,407,871,385,600`)

| LR | Stages `start:len/batch (m x A)` | FLOPs used / F | Nominal tokens | Score gap to real-valued | Updates at `n_min` (real-valued) |
|---|---|---:|---:|---:|---:|
| constant_lr | 0:1248/576 (36x2), 13041:2432/512 (16x4), 17647:5280/448 (8x7), 18926:13888/448 (2x28), 19170:16384/1472 (2x92) | 99.9986% | 20,376,854,528 | 30.7% | 0.0% |
| warmup5_linear95_lr | 0:1056/384 (48x1), 624:1312/832 (26x4), 11139:3072/384 (16x3), 15726:7072/128 (4x4), 17689:16384/64 (2x4) | 99.9995% | 20,503,422,976 | 11.2% | 6.4% |
| wsd5_75_20_lr | 0:1024/256 (32x1), 663:1056/768 (48x2), 9827:1472/832 (26x4), 14328:3872/448 (8x7), 18103:16384/64 (2x4) | 99.9995% | 20,816,885,760 | 37.4% | 0.5% |

## QWEN3-A1B (`c1 = 2071871360`, `c2 = 151424`, `F = 54,199,213,651,446,988,800`)

| LR | Stages `start:len/batch (m x A)` | FLOPs used / F | Nominal tokens | Score gap to real-valued | Updates at `n_min` (real-valued) |
|---|---|---:|---:|---:|---:|
| constant_lr | 0:1504/512 (64x1), 13520:2944/448 (28x2), 17887:6592/384 (16x3), 18977:16352/320 (5x8), 19177:16384/1472 (4x46) | 99.9979% | 20,531,109,888 | 16.5% | 0.0% |
| warmup5_linear95_lr | 0:1120/960 (60x2), 8872:2208/512 (32x2), 13974:4416/256 (16x2), 16647:8416/128 (8x2), 17956:16384/64 (4x2) | 99.9999% | 21,043,326,976 | 8.3% | 6.9% |
| wsd5_75_20_lr | 0:1024/768 (96x1), 8907:1472/768 (48x2), 13949:2880/640 (20x4), 16997:6848/256 (8x4), 18347:16384/64 (4x2) | 99.9994% | 21,583,888,384 | 10.6% | 0.5% |

Notes:

- The batch is not monotone: with warmup it starts small, rises, and falls again as the LR decays; with constant LR the last few dozen updates (at 16384) use batch 1472. The specifications encode it with `batch_size_scheduler.kind = piecewise_linear`.
- With linear decay the real-valued batch sits at `n_min = 64` for 6–7% of the updates (end of training), so the lengths there are an approximation (guide, section 5, check 3).
- Score gap: the score of the 5-stage integer schedule over the score of the real-valued (per-update) solution. For Llama3-1B with real-valued stage batches, `docs/minimax_schedule_guide.md` section 7 lists 29.4% (const), 4.77% (linear), 12.7% (WSD); the larger gaps here come mostly from batches in multiples of 64.
