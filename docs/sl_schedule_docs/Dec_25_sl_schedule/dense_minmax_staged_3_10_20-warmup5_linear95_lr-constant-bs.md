# Llama3-1B (Dense) sequence length schedules for 3, 10 and 20 stages

[Launch instructions](flops_discretization_experiment_launch_prompt.md) · [Schedule plot](minmax_discretization.png) · [PDF](minmax_discretization.pdf)

Launch **three runs** at peak LR **2e-3**, one per stage count. Keep the global batch, learning rate curve and reference FLOPs limit fixed. The completed 5-stage run supplies the training configuration. Do not submit it again.

## Reference run and new run names

Use the W&B entity and project `dynamic_seq_length/FLOPS_Llama3-1B-20B_Fineweb-edu_val-sl-aligned`. The reference run finished all 19,200 updates and logged all 51 validations. Its recorded code revision is `8cc815b78c1548e231052448a9bd5239bec7a75e`. Use the working implementation on the training server and check its resolved settings against this run.

| Peak LR | 5-stage W&B run ID | Reference run name |
|---|---|---|
| 2e-3 | [`66dd16cfeee445708ee9fce358db48fa`](https://wandb.ai/dynamic_seq_length/FLOPS_Llama3-1B-20B_Fineweb-edu_val-sl-aligned/runs/66dd16cfeee445708ee9fce358db48fa) | `minmax_staged_5-warmup_lineardecay_lr-cons_bs-lr_2e-3` |

Use a separate output directory and a fresh run ID for each new run. Substitute the stage count for `{K}` in the directory name `llama3_1b-flops-minmax_staged_{K}-warmup5_linear95_lr-constant-bs`.

| K | `optimizer.learning_rate` | W&B run name |
|---:|---:|---|
| 3 | 2e-3 | `minmax_staged_3-warmup_lineardecay_lr-cons_bs-lr_2e-3` |
| 10 | 2e-3 | `minmax_staged_10-warmup_lineardecay_lr-cons_bs-lr_2e-3` |
| 20 | 2e-3 | `minmax_staged_20-warmup_lineardecay_lr-cons_bs-lr_2e-3` |

## Settings inherited from the reference run

Use `llama3 / 1B` with 16 layers, hidden size 2,048, 32 query heads, 8 KV heads, SwiGLU intermediate size 8,192 and tied input and output weights. The vocabulary has 128,256 entries and the maximum RoPE sequence length is 16,384. Inherit all remaining model and initialization settings from the reference run.

| Setting | Reference value |
|---|---|
| Progress | `progress_mode = flops`, `flops_c1 = 7414710272`, `flops_c2 = 229376`, training `token_budget = 0`, `smoke_test = false` |
| Training | `training.steps = 19200`, `training.seq_len = 16384`, `training.global_batch_size = 256`, `batch_size_scheduler.kind = constant`, `batch_size_scheduler.batch_size = 256` |
| Learning rate | `optimizer.learning_rate = 0.002`, `warmup_steps = 960`, `decay_type = linear`, `decay_ratio = 0.95`, `min_lr_factor = 0`, `total_steps = null` |
| Optimizer | AdamW, `foreach`, betas (0.9, 0.95), epsilon 1e-8, weight decay 0.1, `training.max_norm = 1` |
| Initialization | Random, `debug.seed = 42`, `debug.deterministic = true`, `checkpoint.initial_load_path = null`, `create_seed_checkpoint = false` |
| Precision and runtime | `dtype = float32`, bfloat16 mixed precision parameters, float32 reductions, `loss.num_chunks = 32`, activation checkpointing and compilation disabled |
| Parallelism | 1 node with 8 H200 GPUs, 8 data parallel replicas, shard, tensor, pipeline, context and expert parallel degrees all 1 |
| Training data | `fineweb_edu_long`, `split = train`, `packing = stream`, `infinite = false`, original data order |
| Training path | `/checkpoint/optim/zhiqibu/data/seqlen_assets/data/fineweb_edu_240909_30b_v1` |
| Training manifest SHA-256 | `2ca374652bc4c4f0c8649d58672f30d17cac83a32d915d3d99c4c1e3a0a47da3` |
| Tokenizer | `/checkpoint/optim/zhiqibu/data/seqlen_assets/hf/llama3-tokenizer` |
| Validation artifact | `/checkpoint/optim/zhiqibu/data/seqlen_assets/data/fineweb_edu_240909_val_v1/validation_packed_16384` |
| Validation manifest SHA-256 | `8652035304766d8edc00943b899d04a90ac0fb85d2322f807d4d24141950e831` |
| Validation | `validator.length_mode = both`, `eval_seq_len = 16384`, `eval_local_batch_size = 1`, `validator.token_budget = 15320140`, `validator.token_intervals = 50` |
| Checkpoints | `checkpoint.enable = true`, `async_mode = disabled`, `keep_latest_k = 0`, `last_save_model_only = false`. Retain all ten complete checkpoints. |
| Logging | Online W&B with the original metrics, `metrics.log_freq = 1`, `metrics.x_axis = n_flops_seen` |

## Exact FLOPs budgets

One sequence of length s costs `C(s) = 7414710272 × s + 229376 × s²` FLOPs. The common limit is `F = 19200 × 256 × C(4096) = 168192953407871385600`. Each schedule uses `Σ (end − start) × 256 × C(s)` FLOPs across its stages. Rounding lengths to multiples of 32 leaves a small remainder. Set the exact integer budget below for each K and keep all 19,200 updates.

| K | `flops_budget` | Share of F | Nominal tokens | First index at 16,384 (zero-based) |
|---:|---:|---:|---:|---:|
| 3 | `168117800098848571392` | 99.95532% | 19,475,177,472 | 18,659 |
| 5 (reference) | `168185652157815455744` | 99.99566% | 19,521,961,984 | 18,740 |
| 10 | `168189220769100726272` | 99.99778% | 19,554,131,968 | 18,825 |
| 20 | `168192407138228764672` | 99.99968% | 19,561,553,920 | 18,855 |

## Schedule overrides

Merge the six fields under `fixed` in the selected YAML block into the original `fixed` mapping. Keep `seq_len_scheduler.kind = increasing` and `microbatch_scheduler.kind = piecewise_linear`. Each row covers zero-based indices `[start, end)`, equivalent to one-based training steps `start + 1` through `end`. For K=3, step 17,502 uses length 3,360 and step 17,503 uses 7,264. Microbatch anchors start at step 1 and include steps b and b+1 at every boundary b.

For each length s, the reference rule picks the largest per-GPU microbatch m in {1, 2, 4, 8, 16, 32} satisfying `m × s ≤ 53,248`. Accumulate `A = 32 / m` microbatches so that `8 × m × A = 256`. These values still need a memory check at the new lengths on the training server. A dash in the validation column means that no scheduled validation falls in that stage.

### K = 3 · `minmax_staged_3`

```yaml
fixed:
  flops_budget: 168117800098848571392
  seq_len_scheduler.boundaries: [17502, 18659]
  seq_len_scheduler.lengths: [3360, 7264, 16384]
  training.local_batch_size: 8
  microbatch_scheduler.anchor_steps: [1, 17502, 17503, 18659, 18660]
  microbatch_scheduler.batch_sizes: [8, 8, 4, 4, 2]
```

| Stage | start | end | Updates | Length s | m | A | Validation indices | FLOPs | Nominal tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 17502 | 17502 | 3360 | 8 | 4 | 0–36 | 123,227,475,850,549,002,240 | 15,054,520,320 |
| 2 | 17502 | 18659 | 1157 | 7264 | 4 | 8 | 37–42 | 19,537,902,370,467,872,768 | 2,151,538,688 |
| 3 | 18659 | 19200 | 541 | 16384 | 2 | 16 | 43–50 | 25,352,421,877,831,696,384 | 2,269,118,464 |

### K = 10 · `minmax_staged_10`

```yaml
fixed:
  flops_budget: 168189220769100726272
  seq_len_scheduler.boundaries: [406, 763, 14650, 16775, 17660, 18154, 18467, 18678, 18825]
  seq_len_scheduler.lengths: [1056, 2528, 3392, 4000, 4640, 5856, 7552, 9824, 12704, 16384]
  training.local_batch_size: 32
  microbatch_scheduler.anchor_steps: [1, 406, 407, 763, 764, 14650, 14651, 16775, 16776, 17660, 17661, 18154, 18155, 18467, 18468, 18678, 18679, 18825, 18826]
  microbatch_scheduler.batch_sizes: [32, 32, 16, 16, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 2]
```

| Stage | start | end | Updates | Length s | m | A | Validation indices | FLOPs | Nominal tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 406 | 406 | 1056 | 32 | 1 | 0 | 840,397,340,119,400,448 | 109,756,416 |
| 2 | 406 | 763 | 357 | 2528 | 16 | 2 | — | 1,847,057,913,269,452,800 | 231,038,976 |
| 3 | 763 | 14650 | 13887 | 3392 | 8 | 4 | 1–30 | 98,794,812,489,634,676,736 | 12,058,804,224 |
| 4 | 14650 | 16775 | 2125 | 4000 | 8 | 4 | 31–35 | 18,130,898,255,872,000,000 | 2,176,000,000 |
| 5 | 16775 | 17660 | 885 | 4640 | 8 | 4 | 36–38 | 8,913,466,069,667,020,800 | 1,051,238,400 |
| 6 | 17660 | 18154 | 494 | 5856 | 8 | 4 | 39–40 | 6,485,892,643,581,591,552 | 740,573,184 |
| 7 | 18154 | 18467 | 313 | 7552 | 4 | 8 | 41 | 5,535,068,000,610,156,544 | 605,126,656 |
| 8 | 18467 | 18678 | 211 | 9824 | 4 | 8 | 42–43 | 5,130,408,099,173,105,664 | 530,653,184 |
| 9 | 18678 | 18825 | 147 | 12704 | 4 | 8 | 44 | 4,937,914,588,990,537,728 | 478,076,928 |
| 10 | 18825 | 19200 | 375 | 16384 | 2 | 16 | 45–50 | 17,573,305,368,182,784,000 | 1,572,864,000 |

### K = 20 · `minmax_staged_20`

```yaml
fixed:
  flops_budget: 168192407138228764672
  seq_len_scheduler.boundaries: [342, 501, 676, 865, 11629, 14544, 15897, 16690, 17216, 17593, 17877, 18099, 18277, 18422, 18542, 18642, 18726, 18796, 18855]
  seq_len_scheduler.lengths: [1024, 1728, 2368, 3040, 3392, 3520, 3712, 4096, 4384, 4864, 5408, 6048, 6816, 7744, 8768, 9984, 11296, 12800, 14464, 16384]
  training.local_batch_size: 32
  microbatch_scheduler.anchor_steps: [1, 342, 343, 501, 502, 676, 677, 865, 866, 11629, 11630, 14544, 14545, 15897, 15898, 16690, 16691, 17216, 17217, 17593, 17594, 17877, 17878, 18099, 18100, 18277, 18278, 18422, 18423, 18542, 18543, 18642, 18643, 18726, 18727, 18796, 18797, 18855, 18856]
  microbatch_scheduler.batch_sizes: [32, 32, 16, 16, 16, 16, 16, 16, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 2, 2, 2]
```

| Stage | start | end | Updates | Length s | m | A | Validation indices | FLOPs | Nominal tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 342 | 342 | 1024 | 32 | 1 | 0 | 685,810,705,558,929,408 | 89,653,248 |
| 2 | 342 | 501 | 159 | 1728 | 16 | 2 | — | 549,403,559,460,864,000 | 70,336,512 |
| 3 | 501 | 676 | 175 | 2368 | 16 | 2 | — | 844,222,060,036,096,000 | 106,086,400 |
| 4 | 676 | 865 | 189 | 3040 | 16 | 2 | — | 1,193,174,622,346,936,320 | 147,087,360 |
| 5 | 865 | 11629 | 10764 | 3392 | 8 | 4 | 1–23 | 76,577,184,535,063,560,192 | 9,346,940,928 |
| 6 | 11629 | 14544 | 2915 | 3520 | 8 | 4 | 24–30 | 21,597,559,090,420,121,600 | 2,626,764,800 |
| 7 | 14544 | 15897 | 1353 | 3712 | 8 | 4 | 31–33 | 10,627,943,100,258,975,744 | 1,285,718,016 |
| 8 | 15897 | 16690 | 793 | 4096 | 8 | 4 | 34–35 | 6,946,719,377,731,354,624 | 831,520,768 |
| 9 | 16690 | 17216 | 526 | 4384 | 8 | 4 | 36 | 4,970,768,576,517,505,024 | 590,331,904 |
| 10 | 17216 | 17593 | 377 | 4864 | 8 | 4 | 37–38 | 4,004,460,649,458,434,048 | 469,434,368 |
| 11 | 17593 | 17877 | 284 | 5408 | 8 | 4 | 39 | 3,403,069,947,390,197,760 | 393,183,232 |
| 12 | 17877 | 18099 | 222 | 6048 | 8 | 4 | — | 3,025,414,737,383,915,520 | 343,719,936 |
| 13 | 18099 | 18277 | 178 | 6816 | 4 | 8 | 40 | 2,788,532,957,629,906,944 | 310,591,488 |
| 14 | 18277 | 18422 | 145 | 7744 | 4 | 8 | 41 | 2,642,019,290,164,756,480 | 287,457,280 |
| 15 | 18422 | 18542 | 120 | 8768 | 4 | 8 | 42 | 2,538,888,420,025,958,400 | 269,352,960 |
| 16 | 18542 | 18642 | 100 | 9984 | 4 | 8 | 43 | 2,480,453,779,351,142,400 | 255,590,400 |
| 17 | 18642 | 18726 | 84 | 11296 | 4 | 8 | — | 2,430,486,519,597,760,512 | 242,909,184 |
| 18 | 18726 | 18796 | 70 | 12800 | 4 | 8 | 44 | 2,374,207,455,363,072,000 | 229,376,000 |
| 19 | 18796 | 18855 | 59 | 14464 | 2 | 16 | 45 | 2,344,646,815,741,116,416 | 218,464,256 |
| 20 | 18855 | 19200 | 345 | 16384 | 2 | 16 | 46–50 | 16,167,440,938,728,161,280 | 1,447,034,880 |

## Validation and checkpoint steps

Validate at initialization and at every 2% of this run's FLOPs budget through the final update. The table lists completed update counts in validation index order. Use the last completed update's training length for aligned validation and the first stage's length at initialization. Fixed validation always uses length 16,384.

| K | Validation indices | Completed updates |
|---:|---|---|
| 3 | 0–9 | 0, 478, 956, 1433, 1911, 2388, 2866, 3343, 3821, 4298 |
| 3 | 10–19 | 4776, 5254, 5731, 6209, 6686, 7164, 7641, 8119, 8596, 9074 |
| 3 | 20–29 | 9552, 10029, 10507, 10984, 11462, 11939, 12417, 12894, 13372, 13850 |
| 3 | 30–39 | 14327, 14805, 15282, 15760, 16237, 16715, 17192, 17572, 17771, 17971 |
| 3 | 40–50 | 18170, 18369, 18568, 18698, 18770, 18842, 18914, 18985, 19057, 19129, 19200 |
| 10 | 0–9 | 0, 859, 1331, 1804, 2277, 2750, 3223, 3696, 4168, 4641 |
| 10 | 10–19 | 5114, 5587, 6060, 6532, 7005, 7478, 7951, 8424, 8897, 9369 |
| 10 | 20–29 | 9842, 10315, 10788, 11261, 11734, 12206, 12679, 13152, 13625, 14098 |
| 10 | 30–39 | 14571, 14978, 15372, 15767, 16161, 16555, 16923, 17257, 17591, 17863 |
| 10 | 40–50 | 18119, 18319, 18498, 18636, 18748, 18842, 18913, 18985, 19057, 19129, 19200 |
| 20 | 0–9 | 0, 878, 1351, 1824, 2297, 2770, 3243, 3715, 4188, 4661 |
| 20 | 10–19 | 5134, 5607, 6080, 6552, 7025, 7498, 7971, 8444, 8917, 9389 |
| 20 | 20–29 | 9862, 10335, 10808, 11281, 11749, 12203, 12657, 13111, 13565, 14019 |
| 20 | 30–39 | 14473, 14905, 15333, 15761, 16160, 16544, 16910, 17261, 17577, 17860 |
| 20 | 40–50 | 18108, 18316, 18490, 18633, 18747, 18839, 18913, 18985, 19057, 19129, 19200 |

Save a full checkpoint at every 10% of the budget, corresponding to validation indices 5, 10, …, 50.

| K | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 2388 | 4776 | 7164 | 9552 | 11939 | 14327 | 16715 | 18170 | 18842 | 19200 |
| 10 | 2750 | 5114 | 7478 | 9842 | 12206 | 14571 | 16555 | 18119 | 18842 | 19200 |
| 20 | 2770 | 5134 | 7498 | 9862 | 12203 | 14473 | 16544 | 18108 | 18839 | 19200 |

## How the schedules were computed

The fixed-batch minimax solver computed a continuous schedule from the LR curve, then searched for boundaries and lengths independently for each K. Lengths are multiples of 32. The peak LR scales the curve uniformly. Recomputing K=5 reproduced the reference lengths, boundaries and all 51 validation steps.

The K=20 boundary search reached the default limit of `max_solves=3000`. The table uses the feasible schedule returned by the solver without manual changes.

The following command records the original calculation with NumPy 2.5.2 and SciPy 1.18.1. The solver is separate from this handoff. Use the YAML blocks above directly for training. No solver installation or recomputation is required.

```bash
for K in 3 10 20; do
  python3 scripts/schedule_compute/minimax_schedule.py \
    --mode fixed --c1 7414710272 --c2 229376 --T 19200 \
    --warmup 960 --decay-ratio 0.95 --min-lr-factor 0 \
    --s-lo 1024 --H 16384 --ref-len 4096 --ref-batch 256 \
    --batch 256 --qs 32 --K "$K"
done
```
