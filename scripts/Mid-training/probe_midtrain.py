"""One isolated torchrun per shape. Share a measurement across identical physical workloads."""

import argparse
import itertools
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml
from midtrain_progress import DIM, LAYERS, PARAMETERS, TOK, VOCAB, H, Step, cost

ROOT = Path(__file__).resolve().parent
BUNDLE = Path("/scratch/jhu/sma76/ext-kang/mid_training_assets/bundle")
TOPOLOGIES = {
    "single": (1, 1, 1),
    "ddp": (4, 1, 1),
    "fsdp": (1, 4, 1),
    "cp2": (1, 2, 2),
    "cp4": (1, 1, 4),
}
CASES = list(itertools.product(TOPOLOGIES, (32768, H), ("full", "selective")))
NAMES = ["track1_baseline", "track2_sl_only", "track2_joint", "track2_fixed_tps"]


def memory(topology, s, ac, b=1):
    _, shard, cp = TOPOLOGIES[topology]
    q = shard * cp
    tokens = s * b / cp
    working = PARAMETERS if q == 1 else (DIM * VOCAB + 2 * (PARAMETERS - DIM * VOCAB) / LAYERS)
    # Activation estimate counts block inputs, plus attention intermediates for selective AC.
    return {
        k: v / 2**30
        for k, v in dict(
            fp32_master=4 * PARAMETERS / q,
            adam=8 * PARAMETERS / q,
            grad=4 * PARAMETERS / q,
            bf16=2 * working,
            activations=2 * tokens * DIM * LAYERS * (1 if ac == "full" else 6),
            kv_gather=2 * s * b * DIM * 0.5 * (0 if cp == 1 else (1 if ac == "full" else LAYERS)),
            logits=10 * 512 * VOCAB,
        ).items()
    }


def trial(index, b, out):
    import torch
    import torch.distributed as dist
    from midtrain_trainer import adam, loader, parallelize, setup, update
    from smollm3_model import load_pretrained

    topology, s, ac = CASES[index]
    rep, shard, cp = TOPOLOGIES[topology]
    dp = rep * shard
    device = setup()
    c = yaml.safe_load((ROOT / "configs/track1_baseline.yaml").read_text())
    c.update(
        dp_replicate=rep,
        dp_shard=shard,
        context_parallel_degree=cp,
        activation_checkpoint=ac,
        micro_bs=b,
    )
    source = loader(BUNDLE, dist.get_rank() // cp, dp)
    model = parallelize(
        load_pretrained(BUNDLE / "model", 2e6 if s == 32768 else 5e6, device=device), c, device
    )
    opt = adam(model, c, device)
    iterator = iter(source)
    step = Step(s, b * dp)
    update(model, opt, iterator, source, c, step, device)
    dist.barrier()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    metrics = update(model, opt, iterator, source, c, step, device)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    x = torch.tensor(
        [elapsed, torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
        dtype=torch.float64,
        device=device,
    )
    dist.all_reduce(x, op=dist.ReduceOp.MAX)
    sec, allocated, reserved = x.tolist()
    hardware = torch.cuda.get_device_name()
    capacity = torch.cuda.get_device_properties(device).total_memory
    peak = 989 if "H100" in hardware else 312 if "A100" in hardware else None
    throughput = b * dp * cost(s) / sec / 1e12 / dist.get_world_size()
    families = {}
    for family, n in (("baseline", TOK // s), ("fixed_token", TOK // s), ("fixed_bs48", 48)):
        accum, rem = divmod(n, dp * b)
        families[family] = dict(
            global_batch=n,
            executable=not rem,
            accumulation=None if rem else accum,
            estimated_step_seconds=None if rem else accum * sec,
        )
    if dist.get_rank() == 0:
        result = dict(
            topology=topology,
            length=s,
            ac=ac,
            micro_bs=b,
            gpu=hardware,
            peak_tflops=peak,
            capacity_gib=capacity / 2**30,
            allocated_gib=allocated / 2**30,
            reserved_gib=reserved / 2**30,
            safe=reserved <= 0.95 * capacity,
            seconds=sec,
            tokens_per_second=s * b * dp / sec,
            tflops_per_gpu=throughput,
            mfu=throughput / peak if peak else None,
            metrics=metrics,
            families=families,
            analytical_gib=memory(topology, s, ac, b),
        )
        out.write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    dist.destroy_process_group()


def sweep(index, root):
    topology, s, ac = CASES[index]
    world = math.prod(TOPOLOGIES[topology])
    folder = root / f"{topology}-{s}-{ac}"
    folder.mkdir(parents=True, exist_ok=False)
    # Every larger value is tested in a new process with a fresh allocator.
    low, high = 0, None
    b = 1
    rows = []
    while high is None or high - low > 1:
        out = folder / f"b{b}.json"
        log = folder / f"b{b}.log"
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={world}",
            __file__,
            "--case",
            str(index),
            "--worker",
            str(b),
            "--output",
            str(out),
        ]
        print("launch", cmd, flush=True)
        with log.open("w") as file:
            proc = subprocess.Popen(
                cmd, stdout=file, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                code = proc.wait(timeout=2700)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise
        if code:
            message = log.read_text(errors="replace")
            if "out of memory" not in message.lower() and "OutOfMemoryError" not in message:
                raise RuntimeError(f"Candidate failed outside OOM handling, see {log}")
            row = dict(micro_bs=b, safe=False, oom=True, log=str(log))
        else:
            row = json.loads(out.read_text())
        rows.append(row)
        if row["safe"]:
            low = b
        else:
            high = b
        b = 2 * b if high is None else (low + high) // 2
        summary = dict(
            case=index,
            topology=topology,
            length=s,
            ac=ac,
            max_safe_micro_bs=low,
            max_measured_executable={
                family: max(
                    [0]
                    + [
                        r["micro_bs"]
                        for r in rows
                        if r["safe"] and r["families"][family]["executable"]
                    ]
                )
                for family in ("baseline", "fixed_token", "fixed_bs48")
            },
            upper=high,
            complete=high is not None and high - low == 1,
            trials=rows,
        )
        (folder / "result.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary), flush=True)


def project(root):
    results = [json.loads(p.read_text()) for p in sorted(root.glob("*/result.json"))]
    if len({r["case"] for r in results if r["complete"]}) != len(CASES):
        raise ValueError("Need completed probes for all topologies")
    estimates = {}
    for name in NAMES:
        stages = json.loads((ROOT / "schedules" / f"{name}.json").read_text())["stages"]
        estimates[name] = {}
        for cards in (8, 16):
            cp = cards // 4
            seconds = [0.0, 0.0, 0.0]
            details = []
            for stage in stages:
                s, n = stage["length"], stage["batch"]
                if n % 4:
                    raise ValueError("Batch is incompatible with DP=4")
                nearest = 32768 if s < 49152 else 65536
                ref = next(
                    x
                    for x in results
                    if x["topology"] == f"cp{cp}" and x["length"] == nearest and x["ac"] == "full"
                )
                observed = next(row for row in ref["trials"] if row["micro_bs"] == 1)
                if not observed["safe"] or not observed.get("mfu"):
                    raise RuntimeError(f"No safe throughput calibration for {ref['case']}")
                # Empirical effective MFU includes local CP, Adam and complete recomputation.
                mfu = observed["mfu"]
                accum = n // 4
                nodes = cards // 4
                traffic = 8 * PARAMETERS * (nodes - 1) / nodes
                times = []
                for j, (factor, bandwidth, overlap) in enumerate(
                    [(1.2, 45, 0.7), (1.0, 30, 0.45), (0.7, 18, 0.15)]
                ):
                    compute = 4 * cost(s) / (cards * 989e12 * min(0.8, mfu * factor))
                    network = (1 - overlap) * traffic / (bandwidth * 1e9)
                    elapsed = accum * (compute + network)
                    times.append(elapsed)
                    seconds[j] += (stage["end"] - stage["start"]) * elapsed
                details.append(
                    dict(
                        length=s,
                        accumulation=accum,
                        source_gpu=observed["gpu"],
                        calibration_mfu=mfu,
                        seconds_per_update=times,
                    )
                )
            estimates[name][cards] = dict(hours=[x / 3600 for x in seconds], stages=details)
    path = root / "projection.json"
    path.write_text(
        json.dumps(
            dict(
                measured=results,
                estimated_h100_sxm=estimates,
                assumptions="DP=4, CP local, micro_bs=1, full AC, training only. Optimistic, central, pessimistic scenarios.",
            ),
            indent=2,
        )
    )
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", type=int, choices=range(len(CASES)))
    ap.add_argument("--worker", type=int)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--project", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        for i, (topology, s, ac) in enumerate(CASES):
            print(i, topology, s, ac, memory(topology, s, ac))
    elif args.project:
        print(project(args.output))
    elif args.worker:
        trial(args.case, args.worker, args.output)
    else:
        sweep(args.case, args.output)
