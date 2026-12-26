# QWEN3-A1B (MoE) sequence length schedules for 3, 10 and 20 stages

[Launch instructions](flops_discretization_experiment_launch_prompt.md) · [Schedule plot](minmax_discretization.png) · [PDF](minmax_discretization.pdf)

Launch **three runs** at peak LR **4e-3**, one per stage count. Keep the global batch, learning rate curve and reference FLOPs limit fixed. The completed 5-stage run supplies the training configuration. Do not submit it again.

## Reference run and new run names

Use the W&B entity and project `dynamic_seq_length/FLOPS_QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned`. The reference run finished all 19,200 updates and logged all 51 validations. Its recorded code revision is `8cc815b78c1548e231052448a9bd5239bec7a75e`. Use the working implementation on the training server and check its resolved settings against this run.

| Peak LR | 5-stage W&B run ID | Reference run name |
|---|---|---|
| 4e-3 | [`31a5916faec14b6ab0c41849505cd1ba`](https://wandb.ai/dynamic_seq_length/FLOPS_QWEN3-A1B-20B_Fineweb-edu_val-sl-aligned/runs/31a5916faec14b6ab0c41849505cd1ba) | `minmax_staged_5-warmup_lineardecay_lr-cons_bs-lr_4e-3` |

Use a separate output directory and a fresh run ID for each new run. Substitute the stage count for `{K}` in the directory name `qwen3_a1b-flops-minmax_staged_{K}-warmup5_linear95_lr-constant-bs`.

| K | `optimizer.learning_rate` | W&B run name |
|---:|---:|---|
| 3 | 4e-3 | `minmax_staged_3-warmup_lineardecay_lr-cons_bs-lr_4e-3` |
| 10 | 4e-3 | `minmax_staged_10-warmup_lineardecay_lr-cons_bs-lr_4e-3` |
| 20 | 4e-3 | `minmax_staged_20-warmup_lineardecay_lr-cons_bs-lr_4e-3` |

## Settings inherited from the reference run

Use `qwen3 / moe-1B-seqlen` with 13 layers, hidden size 1,664, 13 query heads and 1 KV head. Each layer uses 16 experts with intermediate size 416 and top-2 softmax routing. Keep `route_norm = true`, `load_balance_coeff = 0.001` and the reference loss implementation. The vocabulary has 128,256 entries and the maximum RoPE sequence length is 16,384. Inherit all remaining model and initialization settings from the reference run.

| Setting | Reference value |
|---|---|
| Progress | `progress_mode = flops`, `flops_c1 = 2071871360`, `flops_c2 = 151424`, training `token_budget = 0`, `smoke_test = false` |
| Training | `training.steps = 19200`, `training.seq_len = 16384`, `training.global_batch_size = 256`, `batch_size_scheduler.kind = constant`, `batch_size_scheduler.batch_size = 256` |
| Learning rate | `optimizer.learning_rate = 0.004`, `warmup_steps = 960`, `decay_type = linear`, `decay_ratio = 0.95`, `min_lr_factor = 0`, `total_steps = null` |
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

One sequence of length s costs `C(s) = 2071871360 × s + 151424 × s²` FLOPs. The common limit is `F = 19200 × 256 × C(4096) = 54199213651446988800`. Each schedule uses `Σ (end − start) × 256 × C(s)` FLOPs across its stages. Rounding lengths to multiples of 32 leaves a small remainder. Set the exact integer budget below for each K and keep all 19,200 updates.

| K | `flops_budget` | Share of F | Nominal tokens | First index at 16,384 (zero-based) |
|---:|---:|---:|---:|---:|
| 3 | `54176624285115744256` | 99.95832% | 18,953,519,104 | 18,701 |
| 5 (reference) | `54189045532942401536` | 99.98124% | 19,044,171,776 | 18,779 |
| 10 | `54198670190888091648` | 99.99900% | 19,096,084,480 | 18,859 |
| 20 | `54198783615119130624` | 99.99921% | 19,112,468,480 | 18,888 |

## Schedule overrides

Merge the six fields under `fixed` in the selected YAML block into the original `fixed` mapping. Keep `seq_len_scheduler.kind = increasing` and `microbatch_scheduler.kind = piecewise_linear`. Each row covers zero-based indices `[start, end)`, equivalent to one-based training steps `start + 1` through `end`. For K=3, step 17,533 uses length 3,264 and step 17,534 uses 7,392. Microbatch anchors start at step 1 and include steps b and b+1 at every boundary b.

For each length s, the reference rule picks the largest per-GPU microbatch m in {1, 2, 4, 8, 16, 32} satisfying `m × s ≤ 106,496`. Accumulate `A = 32 / m` microbatches so that `8 × m × A = 256`. These values still need a memory check at the new lengths on the training server. A dash in the validation column means that no scheduled validation falls in that stage.

### K = 3 · `minmax_staged_3`

```yaml
fixed:
  flops_budget: 54176624285115744256
  seq_len_scheduler.boundaries: [17533, 18701]
  seq_len_scheduler.lengths: [3264, 7392, 16384]
  training.local_batch_size: 32
  microbatch_scheduler.anchor_steps: [1, 17533, 17534, 18701, 18702]
  microbatch_scheduler.batch_sizes: [32, 32, 8, 8, 4]
```

| Stage | start | end | Updates | Length s | m | A | Validation indices | FLOPs | Nominal tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 17533 | 17533 | 3264 | 32 | 1 | 0–34 | 37,594,402,823,457,472,512 | 14,650,294,272 |
| 2 | 17533 | 18701 | 1168 | 7392 | 8 | 4 | 35–41 | 7,053,399,109,033,525,248 | 2,210,267,136 |
| 3 | 18701 | 19200 | 499 | 16384 | 4 | 8 | 42–50 | 9,528,822,352,624,746,496 | 2,092,957,696 |

### K = 10 · `minmax_staged_10`

```yaml
fixed:
  flops_budget: 54198670190888091648
  seq_len_scheduler.boundaries: [398, 762, 14664, 16806, 17702, 18200, 18512, 18718, 18859]
  seq_len_scheduler.lengths: [1024, 2208, 3328, 3808, 4672, 5920, 7648, 9920, 12832, 16384]
  training.local_batch_size: 32
  microbatch_scheduler.anchor_steps: [1, 398, 399, 762, 763, 14664, 14665, 16806, 16807, 17702, 17703, 18200, 18201, 18512, 18513, 18718, 18719, 18859, 18860]
  microbatch_scheduler.batch_sizes: [32, 32, 32, 32, 32, 32, 16, 16, 16, 16, 16, 16, 8, 8, 8, 8, 8, 8, 4]
```

| Stage | start | end | Updates | Length s | m | A | Validation indices | FLOPs | Nominal tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 398 | 398 | 1024 | 32 | 1 | 0 | 232,342,934,081,503,232 | 104,333,312 |
| 2 | 398 | 762 | 364 | 2208 | 32 | 1 | — | 495,079,504,314,630,144 | 205,750,272 |
| 3 | 762 | 14664 | 13902 | 3328 | 32 | 1 | 1–28 | 30,508,051,079,733,706,752 | 11,844,059,136 |
| 4 | 14664 | 16806 | 2142 | 3808 | 16 | 2 | 29–33 | 5,530,384,886,799,532,032 | 2,088,124,416 |
| 5 | 16806 | 17702 | 896 | 4672 | 16 | 2 | 34–36 | 2,978,448,064,995,393,536 | 1,071,644,672 |
| 6 | 17702 | 18200 | 498 | 5920 | 16 | 2 | 37–38 | 2,240,263,058,777,702,400 | 754,728,960 |
| 7 | 18200 | 18512 | 312 | 7648 | 8 | 4 | 39–40 | 1,973,058,066,576,310,272 | 610,861,056 |
| 8 | 18512 | 18718 | 206 | 9920 | 8 | 4 | 41–42 | 1,869,705,023,638,732,800 | 523,141,120 |
| 9 | 18718 | 18859 | 141 | 12832 | 8 | 4 | 43 | 1,859,657,367,070,703,616 | 463,183,872 |
| 10 | 18859 | 19200 | 341 | 16384 | 4 | 8 | 44–50 | 6,511,680,204,899,876,864 | 1,430,257,664 |

### K = 20 · `minmax_staged_20`

```yaml
fixed:
  flops_budget: 54198783615119130624
  seq_len_scheduler.boundaries: [332, 493, 672, 864, 11616, 14551, 15920, 16722, 17254, 17635, 17922, 18145, 18323, 18467, 18585, 18683, 18764, 18832, 18888]
  seq_len_scheduler.lengths: [1024, 1760, 2368, 3008, 3296, 3456, 3648, 4064, 4352, 4832, 5440, 6112, 6912, 7872, 8864, 10048, 11392, 12864, 14528, 16384]
  training.local_batch_size: 32
  microbatch_scheduler.anchor_steps: [1, 332, 333, 493, 494, 672, 673, 864, 865, 11616, 11617, 14551, 14552, 15920, 15921, 16722, 16723, 17254, 17255, 17635, 17636, 17922, 17923, 18145, 18146, 18323, 18324, 18467, 18468, 18585, 18586, 18683, 18684, 18764, 18765, 18832, 18833, 18888, 18889]
  microbatch_scheduler.batch_sizes: [32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4]
```

| Stage | start | end | Updates | Length s | m | A | Validation indices | FLOPs | Nominal tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 332 | 332 | 1024 | 32 | 1 | 0 | 193,813,703,806,681,088 | 87,031,808 |
| 2 | 332 | 493 | 161 | 1760 | 32 | 1 | — | 169,626,285,244,416,000 | 72,540,160 |
| 3 | 493 | 672 | 179 | 2368 | 32 | 1 | — | 263,730,406,772,178,944 | 108,511,232 |
| 4 | 672 | 864 | 192 | 3008 | 32 | 1 | — | 373,667,418,637,074,432 | 147,849,216 |
| 5 | 864 | 11616 | 10752 | 3296 | 32 | 1 | 1–22 | 23,324,511,964,577,660,928 | 9,072,279,552 |
| 6 | 11616 | 14551 | 2935 | 3456 | 16 | 2 | 23–28 | 6,738,937,309,707,632,640 | 2,596,700,160 |
| 7 | 14551 | 15920 | 1369 | 3648 | 16 | 2 | 29–31 | 3,355,104,993,569,931,264 | 1,278,492,672 |
| 8 | 15920 | 16722 | 802 | 4064 | 16 | 2 | 32–33 | 2,242,216,155,968,176,128 | 834,387,968 |
| 9 | 16722 | 17254 | 532 | 4352 | 16 | 2 | 34–35 | 1,618,606,534,869,123,072 | 592,707,584 |
| 10 | 17254 | 17635 | 381 | 4832 | 16 | 2 | 36 | 1,321,297,162,043,129,856 | 471,293,952 |
| 11 | 17635 | 17922 | 287 | 5440 | 16 | 2 | 37 | 1,157,342,808,611,225,600 | 399,687,680 |
| 12 | 17922 | 18145 | 223 | 6112 | 16 | 2 | 38 | 1,045,849,595,091,877,888 | 348,921,856 |
| 13 | 18145 | 18323 | 178 | 6912 | 8 | 4 | 39 | 982,225,945,538,592,768 | 314,966,016 |
| 14 | 18323 | 18467 | 144 | 7872 | 8 | 4 | 40 | 947,156,776,233,467,904 | 290,193,408 |
| 15 | 18467 | 18585 | 118 | 8864 | 8 | 4 | 41 | 914,170,401,156,759,552 | 267,763,712 |
| 16 | 18585 | 18683 | 98 | 10048 | 8 | 4 | 42 | 905,834,336,236,863,488 | 252,084,224 |
| 17 | 18683 | 18764 | 81 | 11392 | 8 | 4 | — | 896,919,330,216,738,816 | 236,224,512 |
| 18 | 18764 | 18832 | 68 | 12864 | 8 | 4 | 43 | 900,177,683,495,780,352 | 223,936,512 |
| 19 | 18832 | 18888 | 56 | 14528 | 4 | 8 | 44 | 889,693,853,404,102,656 | 208,273,408 |
| 20 | 18888 | 19200 | 312 | 16384 | 4 | 8 | 45–50 | 5,957,900,949,937,717,248 | 1,308,622,848 |

## Validation and checkpoint steps

Validate at initialization and at every 2% of this run's FLOPs budget through the final update. The table lists completed update counts in validation index order. Use the last completed update's training length for aligned validation and the first stage's length at initialization. Fixed validation always uses length 16,384.

| K | Validation indices | Completed updates |
|---:|---|---|
| 3 | 0–9 | 0, 506, 1011, 1516, 2022, 2527, 3032, 3538, 4043, 4548 |
| 3 | 10–19 | 5054, 5559, 6064, 6570, 7075, 7580, 8086, 8591, 9096, 9602 |
| 3 | 20–29 | 10107, 10612, 11118, 11623, 12128, 12634, 13139, 13644, 14150, 14655 |
| 3 | 30–39 | 15160, 15666, 16171, 16676, 17182, 17588, 17767, 17947, 18126, 18306 |
| 3 | 40–50 | 18485, 18665, 18747, 18803, 18860, 18917, 18974, 19030, 19087, 19144, 19200 |
| 10 | 0–9 | 0, 925, 1419, 1913, 2407, 2901, 3395, 3889, 4383, 4877 |
| 10 | 10–19 | 5371, 5864, 6358, 6852, 7346, 7840, 8334, 8828, 9322, 9816 |
| 10 | 20–29 | 10310, 10804, 11298, 11792, 12286, 12780, 13274, 13768, 14262, 14742 |
| 10 | 30–39 | 15162, 15582, 16001, 16421, 16833, 17159, 17486, 17783, 18024, 18246 |
| 10 | 40–50 | 18418, 18566, 18685, 18778, 18860, 18917, 18973, 19030, 19087, 19144, 19200 |
| 20 | 0–9 | 0, 903, 1403, 1902, 2402, 2902, 3401, 3901, 4401, 4900 |
| 20 | 10–19 | 5400, 5900, 6399, 6899, 7399, 7898, 8398, 8898, 9397, 9897 |
| 20 | 20–29 | 10397, 10897, 11396, 11880, 12353, 12825, 13297, 13769, 14241, 14703 |
| 20 | 30–39 | 15145, 15587, 16016, 16404, 16786, 17142, 17469, 17761, 18015, 18231 |
| 20 | 40–50 | 18410, 18559, 18681, 18777, 18854, 18917, 18973, 19030, 19087, 19144, 19200 |

Save a full checkpoint at every 10% of the budget, corresponding to validation indices 5, 10, …, 50.

| K | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 2527 | 5054 | 7580 | 10107 | 12634 | 15160 | 17588 | 18485 | 18917 | 19200 |
| 10 | 2901 | 5371 | 7840 | 10310 | 12780 | 15162 | 17159 | 18418 | 18917 | 19200 |
| 20 | 2902 | 5400 | 7898 | 10397 | 12825 | 15145 | 17142 | 18410 | 18917 | 19200 |

## How the schedules were computed

The fixed-batch minimax solver computed a continuous schedule from the LR curve, then searched for boundaries and lengths independently for each K. Lengths are multiples of 32. The peak LR scales the curve uniformly. Recomputing K=5 reproduced the reference lengths, boundaries and all 51 validation steps.

The K=20 boundary search reached the default limit of `max_solves=3000`. The table uses the feasible schedule returned by the solver without manual changes.

The following command records the original calculation with NumPy 2.5.2 and SciPy 1.18.1. The solver is separate from this handoff. Use the YAML blocks above directly for training. No solver installation or recomputation is required.

```bash
for K in 3 10 20; do
  python3 scripts/schedule_compute/minimax_schedule.py \
    --mode fixed --c1 2071871360 --c2 151424 --T 19200 \
    --warmup 960 --decay-ratio 0.95 --min-lr-factor 0 \
    --s-lo 1024 --H 16384 --ref-len 4096 --ref-batch 256 \
    --batch 256 --qs 32 --K "$K"
done
```
