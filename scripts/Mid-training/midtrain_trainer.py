"""Packed long-context training. CP ranks own disjoint query and target stripes."""

import hashlib
import json
import os
import random
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from midtrain_progress import H, cost, lr_factors
from smollm3_model import load_pretrained
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.nn.functional import all_gather
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from torch.nn.parallel import DistributedDataParallel
from torchtitan.models.common.attention import FlexAttention
from train_midtrain import accumulation_for_step, micro_bs_for_step

from torchtitan_dynamic_seq_len.assets import digest, read_json
from torchtitan_dynamic_seq_len.data.fixed_validation import (
    FixedBudgetValidator,
    FrozenValidationArtifact,
)
from torchtitan_dynamic_seq_len.data.long_documents import LongDocumentBatchDataLoader


def setup(seed=123):
    rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(rank)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", rank), timeout=timedelta(minutes=15)
    )
    # Pin one Triton kernel choice across fresh processes.
    FlexAttention._compiled_flex_attn = torch.compile(flex_attention, dynamic=False)
    return torch.device("cuda", rank)


def packed_mask(positions, start, length, block=128):
    """Compute document block overlap directly, avoiding a quadratic dense mask."""
    total = positions.shape[1]
    doc = positions.eq(0).cumsum(1)
    q0 = torch.arange(start, start + length, block, device=doc.device)
    k0 = torch.arange(0, total, block, device=doc.device)
    q1 = (q0 + block - 1).clamp_max(start + length - 1)
    k1 = (k0 + block - 1).clamp_max(total - 1)
    valid = (
        (q1[:, None] >= k0)
        & (doc[:, q0, None] <= doc[:, None, k1])
        & (doc[:, q1, None] >= doc[:, None, k0])
    )
    full = (q0[:, None] >= k1) & (doc[:, q1, None] == doc[:, None, k0])

    def pack(v):
        counts = v.sum(-1, dtype=torch.int32)[:, None]
        ids = v.int().argsort(dim=-1, descending=True, stable=True).int()[:, None]
        return counts.contiguous(), ids.contiguous()

    def mask(b, h, q, k):
        return (q + start >= k) & (
            doc[b, (q + start).clamp_max(total - 1)] == doc[b, k.clamp_max(total - 1)]
        )

    return BlockMask.from_kv_blocks(
        *pack(valid & ~full),
        *pack(full),
        BLOCK_SIZE=block,
        mask_mod=mask,
        seq_lengths=(length, total),
    )


class ContextAttention(torch.nn.Module):
    def __init__(self, inner, group):
        super().__init__()
        self.inner = inner
        self.group = group

    def forward(self, q, k, v, **kwargs):
        # Autograd sums dK/dV for the local stripe via reduce-scatter.
        kv = torch.cat(all_gather(torch.stack([k, v]), group=self.group), dim=2)
        return self.inner(q, kv[0], kv[1], **kwargs)


def parallelize(model, c, device, fp32=False):
    cp = c["context_parallel_degree"]
    replicas = c["dp_replicate"]
    width = c["dp_shard"] * cp
    if cp > 1:
        groups = [
            dist.new_group(list(range(j, j + cp))) for j in range(0, dist.get_world_size(), cp)
        ]
        group = groups[dist.get_rank() // cp]
    if width > 1:
        shape = (replicas, width) if replicas > 1 else (width,)
        mesh = init_device_mesh(device.type, shape)
        policy = MixedPrecisionPolicy(
            param_dtype=torch.float32 if fp32 else torch.bfloat16, reduce_dtype=torch.float32
        )
    for idx, layer in model.layers.items():
        if isinstance(layer.attention.inner_attention, FlexAttention):
            layer.attention.inner_attention.kernel_options = {"BACKEND": "TRITON"}
        if cp > 1:
            layer.attention.inner_attention = ContextAttention(
                layer.attention.inner_attention, group
            )
        if c["activation_checkpoint"] == "full":
            model.layers[idx] = layer = checkpoint_wrapper(layer, preserve_rng_state=False)
        else:
            layer.feed_forward = checkpoint_wrapper(layer.feed_forward, preserve_rng_state=False)
        if width > 1:
            fully_shard(layer, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
    if width > 1:
        fully_shard(model, mesh=mesh, mp_policy=policy, reshard_after_forward=False)
    elif replicas > 1:
        return DistributedDataParallel(model, broadcast_buffers=False, gradient_as_bucket_view=True)
    return model


def bare(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def loader(root, rank, dp):
    info = read_json(root / "data/manifest.json")
    tokenizer = SimpleNamespace(
        tokenizer_path=root / "model", get_vocab_size=lambda: info["tokenizer"]["vocab_size"]
    )
    config = LongDocumentBatchDataLoader.Config(
        dataset_path=str(root / "data"), packing="stream", infinite=True, pin_memory=False
    )
    return LongDocumentBatchDataLoader(
        config, dp_world_size=dp, dp_rank=rank, tokenizer=tokenizer, seq_len=H, local_batch_size=1
    )


def microbatch(model, batch, device, cp, fp32=False):
    features, labels = batch
    width = labels.size(1) // cp
    start = dist.get_rank() % cp * width
    sl = slice(start, start + width)
    x = features["input"][:, sl].contiguous().to(device)
    pos = features["positions"].to(device)
    target = labels[:, sl].contiguous().to(device)
    mask = packed_mask(pos, start, width)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=not fp32):
        loss = model(x, pos[:, sl].contiguous(), mask, labels=target)
    return loss, (target != -100).sum()


class MidTrainValidator(FixedBudgetValidator):
    def __init__(self, root, dp, cp, device, fp32=False):
        path = root / "validation"
        info = read_json(path / "manifest.json")
        self.fixed = info["sequence_length"]
        self.artifact = FrozenValidationArtifact(
            path,
            token_budget=info["token_budget"],
            sequence_length=self.fixed,
            tokenizer_path=root / "model",
        )
        self.dp, self.cp, self.device, self.fp32 = dp, cp, device, fp32

    @torch.no_grad()
    def validate(self, model, step, *, length):
        model.eval()
        metrics = {}
        for name, size in [("fixed", self.fixed), ("aligned", length)]:
            totals = torch.zeros(2, device=self.device, dtype=torch.float64)
            for batch in self.artifact.aligned_batches(
                size, dp_world_size=self.dp, dp_rank=dist.get_rank() // self.cp, local_batch_size=1
            ):
                loss, count = microbatch(model, batch, self.device, self.cp, self.fp32)
                totals += torch.stack((loss.double(), count.double()))
            gathered = [torch.empty_like(totals) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered, totals)
            totals = torch.stack(gathered, dim=0).sum(dim=0)
            if totals[1].item() != self.artifact.token_budget:
                raise RuntimeError("Frozen target count mismatch")
            metrics["loss_" + name] = (totals[0] / totals[1]).item()
            metrics["seq_len_" + name] = size
            metrics["evaluated_tokens"] = int(totals[1].item())
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.reshard()
        model.train()
        return metrics


def adam(model, c, device):
    matrices, vectors = [], []
    embedding = bare(model).tok_embeddings.weight
    for p in model.parameters():
        (vectors if p.ndim < 2 or p is embedding else matrices).append(p)
    return torch.optim.AdamW(
        [
            dict(params=matrices, weight_decay=c["weight_decay"]),
            dict(params=vectors, weight_decay=0.0),
        ],
        lr=c["peak_lr"],
        betas=tuple(c["betas"]),
        eps=c["eps"],
        fused=device.type == "cuda",
    )


def update(model, opt, iterator, source, c, step, device, fp32=False, inspect_grad=None):
    cp = c["context_parallel_degree"]
    mb = micro_bs_for_step(c, step)
    accum = accumulation_for_step(c, step)
    source.set_batch_shape(seq_len=step.length, microbatch_size=mb)
    batches = [next(iterator) for _ in range(accum)]
    count = sum(int((y != -100).sum()) for _, y in batches)
    total = torch.tensor(count, device=device, dtype=torch.int64)
    dist.all_reduce(total)
    total = total // cp
    opt.zero_grad(set_to_none=True)
    numerator = torch.zeros((), device=device, dtype=torch.float64)
    for batch in batches:
        loss, _ = microbatch(model, batch, device, cp, fp32)
        numerator += loss.detach().double()
        # DDP and FSDP average over DP x CP. Each valid label appears on one CP rank.
        (loss * (dist.get_world_size() / total.float())).backward()
    dist.all_reduce(numerator)
    if inspect_grad:
        inspect_grad(model)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), c["clip"], error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return dict(
        loss=(numerator / total).item(),
        valid_labels=int(total.item()),
        grad_norm=norm.item(),
        micro_bs=mb,
        grad_accum=accum,
    )


def checkpoint_tensors(model, opt):
    # Named parameters serialize a tied matrix once. AdamW state uses the same DTensor placement.
    params = dict(bare(model).named_parameters())
    if opt.state and not all(p in opt.state for p in params.values()):
        raise RuntimeError("Optimizer and checkpoint parameters are not identical")
    return {
        "model": {k: p.detach() for k, p in params.items()},
        "optimizer": {k: dict(opt.state[p]) for k, p in params.items() if p in opt.state},
    }


def hash_state(model, opt, meta):
    h = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    for kind, values in checkpoint_tensors(model, opt).items():
        for name, val in sorted(values.items()):
            for key, x in sorted((val if isinstance(val, dict) else {"weight": val}).items()):
                if hasattr(x, "to_local"):
                    x = x.to_local()
                h.update((kind + name + key).encode())
                h.update(memoryview(x.detach().cpu().contiguous().numpy()).cast("B"))
    return h.hexdigest()


class MidTrainCheckpointManager:
    """Synchronous DCP, including step zero, with no automatic retention limit."""

    def __init__(self, root, model, opt, source, signature):
        self.root, self.model, self.opt, self.source, self.signature = (
            root,
            model,
            opt,
            source,
            signature,
        )

    def metadata(self, state):
        return dict(
            midtrain_state=state,
            dataloader=self.source.dataset.state_dict(),
            lr_scheduler=dict(completed=state["step"], last_lr=self.opt.param_groups[0]["lr"]),
            signature=self.signature,
            optimizer_initialized=bool(self.opt.state),
        )

    def save(self, state, pct):
        step = state["step"]
        path = self.root / f"step-{step}"
        data = checkpoint_tensors(self.model, self.opt)
        all_meta = [None] * dist.get_world_size()
        dist.all_gather_object(all_meta, self.metadata(state))
        data["ranks"] = json.dumps(all_meta, sort_keys=True)
        if path.exists():
            raise FileExistsError(path)
        dist.barrier()
        dcp.save(data, checkpoint_id=path)
        if dist.get_rank() == 0:
            file = path / "progress_milestone.json"
            file.with_suffix(".tmp").write_text(
                json.dumps(dict(percent=pct, **all_meta[0]), indent=2)
            )
            file.with_suffix(".tmp").replace(file)
        dist.barrier()

    @torch.no_grad()
    def load(self, path):
        marker = read_json(path / "progress_milestone.json")
        if marker["signature"] != self.signature:
            raise ValueError("Checkpoint configuration, assets or schedule differ")
        if marker["optimizer_initialized"]:
            for p in self.model.parameters():
                self.opt.state[p] = dict(
                    step=torch.zeros((), device=p.device if self.opt.defaults["fused"] else "cpu"),
                    exp_avg=torch.zeros_like(p),
                    exp_avg_sq=torch.zeros_like(p),
                )
        tensors = checkpoint_tensors(self.model, self.opt)
        tensors["ranks"] = ""
        dcp.load(tensors, checkpoint_id=path)
        metadata = json.loads(tensors["ranks"])[dist.get_rank()]
        if (
            metadata["signature"] != self.signature
            or metadata["midtrain_state"] != marker["midtrain_state"]
        ):
            raise ValueError("Damaged checkpoint")
        self.source.dataset.load_state_dict(metadata["dataloader"])
        state = metadata["midtrain_state"]
        bare(self.model).update_rope_theta(state["rope_theta"])
        for group in self.opt.param_groups:
            group["lr"] = metadata["lr_scheduler"]["last_lr"]
        return state


def train(c, plan, args):
    device = setup(c.get("seed", 123))
    root = Path(c["bundle"])
    rank = dist.get_rank()
    cp = c["context_parallel_degree"]
    dp = dist.get_world_size() // cp
    signature = hashlib.sha256(
        json.dumps(
            [
                {k: v for k, v in c.items() if k != "wandb"},
                plan.summary(),
                [(s.batch, s.length) for s in plan.steps],
                digest(root / "bundle.json"),
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    source = loader(root, rank // cp, dp)
    validator = MidTrainValidator(root, dp, cp, device)
    model = load_pretrained(root / "model", c["rope_theta"], device=device)
    model = parallelize(model, c, device)
    opt = adam(model, c, device)
    manager = MidTrainCheckpointManager(out / "checkpoints", model, opt, source, signature)
    state = dict(step=0, stage_index=0, rope_theta=c["rope_theta"], n_tokens_seen=0, n_flops_seen=0)
    if args.resume:
        state = manager.load(args.resume)
    f = lr_factors(len(plan.steps), c["lr_scheduler_mode"])
    run = None
    if rank == 0 and c["wandb"] != "disabled":
        import wandb

        run = wandb.init(
            entity=c["entity"],
            project=c["project"],
            mode=c["wandb"],
            dir=str(out),
            name=out.name,
            config=c,
        )
        (out / "wandb_run.json").write_text(
            json.dumps(dict(path=run.path, url=run.url, mode=c["wandb"]))
        )
    if (
        c.get("save_step_zero", True)
        and state["step"] == 0
        and not args.resume
        and not args.replay
    ):
        manager.save(state, 0)
    iterator = iter(source)
    stop = args.stop or len(f)
    if not state["step"] < stop <= len(f):
        raise ValueError("Invalid stop step")
    peak_tflops = None
    if device.type == "cuda":
        hw = torch.cuda.get_device_name(device)
        peak_tflops = 989.0 if "H100" in hw else 312.0 if "A100" in hw else None
    for u in range(state["step"], stop):
        for transition in c["stage_transitions"]:
            if transition["after"] == u:
                if c["reset_optimizer_on_transition"]:
                    opt.state.clear()
                state["stage_index"] += 1
                if "rope_theta" in transition and transition["rope_theta"] != state["rope_theta"]:
                    state["rope_theta"] = transition["rope_theta"]
                    bare(model).update_rope_theta(state["rope_theta"])
        for group in opt.param_groups:
            group["lr"] = c["peak_lr"] * f[u]
        step = plan.steps[u]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        stats = update(model, opt, iterator, source, c, step, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        step_sec = max(time.perf_counter() - t0, 1e-9)
        t = u + 1
        state.update(step=t, n_tokens_seen=plan.tokens[t], n_flops_seen=plan.flops[t])
        step_tokens = step.batch * step.length
        step_flops = step.batch * cost(step.length)
        tflops_gpu = step_flops / step_sec / 1e12 / dist.get_world_size()
        stats.update(
            **state,
            lr=opt.param_groups[0]["lr"],
            length=step.length,
            batch=step.batch,
            flops_progress_pct=100.0 * plan.flops[t] / plan.effective_budget,
            step_seconds=step_sec,
            tokens_per_second=step_tokens / step_sec,
            tflops_per_gpu=tflops_gpu,
        )
        if peak_tflops:
            stats["mfu"] = tflops_gpu / peak_tflops
        if device.type == "cuda":
            stats["max_memory_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
            stats["max_memory_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30
        if t % c["validation_interval"] == 0 or t == len(f):
            stats.update(validator.validate(model, t, length=step.length))
        if rank == 0:
            print(json.dumps(stats), flush=True)
            with (out / "metrics.jsonl").open("a") as file:
                print(json.dumps(stats), file=file)
            if run:
                val_log = {}
                if "loss_fixed" in stats:
                    val_log["validation_metrics/loss"] = stats["loss_fixed"]
                    val_log["validation_metrics/loss_fixed"] = stats["loss_fixed"]
                    val_log["validation_metrics/loss_aligned"] = stats["loss_aligned"]
                    val_log["validation_metrics/seq_len_fixed"] = stats["seq_len_fixed"]
                    val_log["validation_metrics/seq_len_aligned"] = stats["seq_len_aligned"]
                    val_log["validation_metrics/evaluated_tokens"] = stats["evaluated_tokens"]
                run.log({**stats, **val_log}, step=t)
        if t in plan.milestones and not args.replay:
            manager.save(state, plan.milestones[t])
        if t in c.get("compare_steps", []):
            checksum = hash_state(model, opt, manager.metadata(state))
            (out / f"state-{t}-{rank}.sha256").write_text(checksum)
    if run:
        run.finish()
    dist.barrier()
    dist.destroy_process_group()
