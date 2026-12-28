"""Dry-run or launch via torchrun. All paths inside YAML resolve relative to the YAML."""

import argparse
import json
import os
from pathlib import Path

import yaml
from midtrain_progress import Progress, lr_factors


def micro_bs_for_step(config, step):
    return step.micro_bs if step.micro_bs is not None else config["micro_bs"]


def accumulation_for_step(config, step):
    dp = config["dp_replicate"] * config["dp_shard"]
    mb = micro_bs_for_step(config, step)
    n, r = divmod(step.batch, dp * mb)
    if r or n < 1:
        raise ValueError(
            f"Global batch {step.batch} incompatible with DP {dp} and micro_bs {mb}"
        )
    return n


def validate_dynamic(config, plan):
    for key in (
        "dp_replicate",
        "dp_shard",
        "context_parallel_degree",
        "micro_bs",
        "validation_interval",
    ):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(key)
    cp = config["context_parallel_degree"]
    if config["attention"] != "flex" or config["activation_checkpoint"] not in (
        "full",
        "selective",
    ):
        raise ValueError(
            "Need packed flex attention with full or selective activation checkpointing"
        )
    for step in set(plan.steps):
        if step.length % cp:
            raise ValueError("Uneven sequence shards")
        accumulation_for_step(config, step)
    total = len(plan.steps)
    factors = lr_factors(total, config["lr_scheduler_mode"])
    if min(factors) <= 0:
        raise ValueError("Nonpositive learning rate")
    boundaries = [x["after"] for x in config["stage_transitions"]]
    if boundaries != ([total // 2] if config["lr_scheduler_mode"] == "two_stage_cosine" else []):
        raise ValueError("Inconsistent transition and LR cycles")
    return config["dp_replicate"] * config["dp_shard"] * cp


def read_plan(path):
    config = yaml.safe_load(path.read_text())
    schedule = json.loads((path.parent / config["schedule"]).read_text())
    config["bundle"] = str((path.parent / config["bundle"]).resolve())
    include_step_zero = config.get("save_step_zero", True)
    plan = Progress(
        schedule["stages"],
        schedule["mode"],
        schedule["reference_budget"],
        include_step_zero=include_step_zero,
    )
    if (
        schedule.get("lr_scheduler_mode", config["lr_scheduler_mode"])
        != config["lr_scheduler_mode"]
    ):
        raise ValueError("Schedules disagree")
    for k, v in plan.summary().items():
        if k in schedule and json.loads(json.dumps(v)) != schedule[k]:
            raise ValueError(f"Invalid stored {k}")
    return config, plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True, nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--wandb", choices=["online", "offline", "disabled"])
    ap.add_argument("--cp", type=int)
    ap.add_argument("--shard", type=int)
    ap.add_argument("--replicate", type=int)
    ap.add_argument("--micro-bs", type=int)
    ap.add_argument("--stop", type=int)
    ap.add_argument(
        "--replay", action="store_true", help="Run verification without writing new checkpoints"
    )
    args = ap.parse_args()
    if not args.dry_run and (not args.output or len(args.config) != 1):
        ap.error("Training requires --output and one config")
    for file in args.config:
        c, plan = read_plan(file)
        for key, value in dict(
            context_parallel_degree=args.cp,
            dp_shard=args.shard,
            dp_replicate=args.replicate,
            micro_bs=args.micro_bs,
            wandb=args.wandb,
        ).items():
            if value is not None:
                c[key] = value
        if args.bundle:
            c["bundle"] = str(args.bundle.resolve())
        world = validate_dynamic(c, plan)
        print(json.dumps(dict(config=file.name, world=world, **plan.summary())), flush=True)
        if args.dry_run:
            continue
        if world != int(os.environ.get("WORLD_SIZE", 1)):
            ap.error("torchrun world size must match DP x CP")
        from midtrain_trainer import train

        train(c, plan, args)


if __name__ == "__main__":
    main()
