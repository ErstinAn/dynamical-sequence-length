"""Four-GPU control and exact fresh-process DCP comparisons with bounded scratch use."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from midtrain_progress import PARAMETERS, Progress
from probe_midtrain import BUNDLE, ROOT
from train_midtrain import validate_dynamic

SUITES = {
    "baseline": ("tokens", [(10, 32768, 8), (20, 65536, 4)]),
    "fixed_token": ("flops", [(6, 16384, 16), (12, 32768, 8), (20, 65536, 4)]),
    "fixed_bs48": ("tokens", [(6, 16384, 48), (12, 32768, 48), (20, 65536, 48)]),
}


def configure(name, wandb):
    mode, rows = SUITES[name]
    stages = []
    start = 0
    for end, s, n in rows:
        stages.append(dict(start=start, end=end, length=s, batch=n))
        start = end
    plan = Progress(stages, mode)
    c = yaml.safe_load((ROOT / "configs/track1_baseline.yaml").read_text())
    c.update(
        schedule="smoke.json",
        bundle=str(BUNDLE),
        validation_interval=5,
        wandb=wandb,
        dp_replicate=1,
        dp_shard=4,
        context_parallel_degree=1,
        micro_bs=1,
        save_step_zero=True,
    )
    if name == "baseline":
        c["stage_transitions"][0]["after"] = 10
        # Compare the first update, both sides of the transition and the final state.
        replays = [(0, 2), (8, 12), (10, 12), (12, 14)]
    else:
        c.update(
            lr_scheduler_mode="single_cosine",
            stage_transitions=[],
            rope_theta=5000000,
            reset_optimizer_on_transition=False,
        )
        if name == "fixed_token":
            c.update(dp_shard=2, context_parallel_degree=2)
        middle = next(k for k, v in plan.milestones.items() if v == 50)
        replays = [(0, 2), (middle, middle + 2)]
    c["compare_steps"] = sorted({j for i, j in replays} | {20})
    assert validate_dynamic(c, plan) == 4 and all(i in plan.milestones for i, j in replays)
    return c, dict(stages=stages, **plan.summary()), replays


def launch(n, *cmd):
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={n}",
        *map(str, cmd),
    ]
    print(command, flush=True)
    subprocess.run(command, check=True)


def verify_online(out):
    import wandb

    run = json.loads((out / "wandb_run.json").read_text())
    if run["mode"] != "online" or not run["path"].startswith("dynamic_seq_length/debug/"):
        raise ValueError("Expected online debug run")
    remote = wandb.Api(timeout=120).run(run["path"])
    for key in ("loss_fixed", "loss_aligned", "n_tokens_seen", "n_flops_seen"):
        if key not in remote.summary:
            raise RuntimeError(f"W&B missing {key}")
    return run


def history(path):
    return {
        m["step"]: m for m in map(json.loads, (path / "metrics.jsonl").read_text().splitlines())
    }


def suite(name, out, wandb, release):
    c, schedule, replays = configure(name, wandb)
    out.mkdir(parents=True)
    expected = PARAMETERS * (4 + 10 * 12)
    if shutil.disk_usage(out).free < expected + 16 * 2**30:
        raise RuntimeError(f"{out} needs {expected / 2**30:.1f} GiB plus a 16 GiB reserve")
    (out / "smoke.json").write_text(json.dumps(schedule))
    config = out / "smoke.yaml"
    config.write_text(yaml.safe_dump(c))
    control = out / "control"
    train = ROOT / "train_midtrain.py"
    launch(4, train, "--config", config, "--output", control)
    metrics = history(control)
    checkpoints = control / "checkpoints"
    milestones = sorted(checkpoints.glob("step-*"))
    if len(milestones) != 11 or sorted(metrics) != list(range(1, 21)):
        raise RuntimeError("Incomplete control")
    summary = {"milestones": {}, "replays": []}
    for step, pct in schedule["milestones"].items():
        path = checkpoints / f"step-{step}"
        marker = json.loads((path / "progress_milestone.json").read_text())
        size = sum(p.stat().st_size for p in path.glob("*.distcp"))
        if (
            marker["percent"] != pct
            or not (path / ".metadata").exists()
            or size < PARAMETERS * (12 if step else 4)
            or marker["optimizer_initialized"] != (step > 0)
        ):
            raise RuntimeError(f"Incomplete full checkpoint {step}")
        summary["milestones"][step] = dict(bytes=size, **marker)
    for step in (5, 10, 15, 20):
        assert (
            metrics[step]["evaluated_tokens"]
            == json.loads((BUNDLE / "validation/manifest.json").read_text())["token_budget"]
        )
        assert all(0 < metrics[step][key] < 100 for key in ("loss_fixed", "loss_aligned"))
    for start, stop in replays:
        replay = out / f"resume-{start}"
        launch(
            4,
            train,
            "--config",
            config,
            "--resume",
            checkpoints / f"step-{start}",
            "--output",
            replay,
            "--stop",
            stop,
            "--replay",
            "--wandb",
            "disabled",
        )
        got_hist = history(replay)
        exp_hist = {k: metrics[k] for k in range(start + 1, stop + 1)}
        if got_hist.keys() != exp_hist.keys():
            raise RuntimeError(f"Step keys mismatch after step {start}")
        telemetry = {
            "step_seconds",
            "tokens_per_second",
            "tflops_per_gpu",
            "mfu",
            "max_memory_allocated_gib",
            "max_memory_reserved_gib",
        }
        for k in exp_hist:
            for field, ev in exp_hist[k].items():
                if field in telemetry:
                    continue
                gv = got_hist[k].get(field)
                if isinstance(ev, float):
                    if not isinstance(gv, (int, float)) or abs(ev - gv) > 1e-6 * max(1.0, abs(ev)):
                        raise RuntimeError(
                            f"Float mismatch at step {k} ({field}) after resume {start}: {ev} vs {gv}"
                        )
                elif ev != gv:
                    raise RuntimeError(
                        f"Exact mismatch at step {k} ({field}) after resume {start}: {ev} vs {gv}"
                    )
        for rank in range(4):
            file = f"state-{stop}-{rank}.sha256"
            if (control / file).read_bytes() != (replay / file).read_bytes():
                raise RuntimeError(f"State mismatch on rank {rank} at {stop}")
        summary["replays"].append(dict(start=start, stop=stop, exact=True))
    if wandb == "online":
        summary["wandb"] = verify_online(control)
    summary["retained"] = not release
    (out / "verified.json").write_text(json.dumps(summary, indent=2))
    print(name, summary["replays"], flush=True)
    # Only remove this invocation's temporary DCP data after exact verification.
    # Retain every marker, metric, DCP schema and per-rank comparison digest.
    if release:
        for file in checkpoints.glob("step-*/*.distcp"):
            file.unlink()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path)
    ap.add_argument("--suite", choices=[*SUITES, "agreement", "controls", "all"], default="all")
    ap.add_argument("--wandb", choices=["online", "offline", "disabled"], default="online")
    ap.add_argument("--release-verified-weights", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        for name in SUITES:
            print(name, configure(name, args.wandb))
        print(
            "free bytes",
            shutil.disk_usage(BUNDLE).free,
            "one set plus reserve",
            PARAMETERS * 124 + 16 * 2**30,
        )
    else:
        if args.suite in ("all", "agreement"):
            for n in (1, 4):
                launch(n, ROOT / "tests/distributed.py", args.output / "agreement")
        for name in SUITES:
            if args.suite in ("all", "controls", name):
                suite(
                    name,
                    args.output / name,
                    args.wandb,
                    args.release_verified_weights
                    or (args.suite in ("all", "controls") and name != "fixed_bs48"),
                )
