"""Compare a tiny four-block model to a fresh single-device control on identical packed targets."""

import argparse
import json
from pathlib import Path

import conftest  # noqa: F401
import numpy as np
import torch
import torch.distributed as dist
from midtrain_progress import Progress
from midtrain_trainer import (
    FrozenValidationArtifact,
    MidTrainCheckpointManager,
    MidTrainValidator,
    adam,
    bare,
    checkpoint_tensors,
    hash_state,
    parallelize,
    setup,
    update,
)
from smollm3_model import smollm3_config
from test_smollm3_model import tiny


class CpuAttention(torch.nn.Module):
    """CPU oracle for the sparse mask and the CP gather. GPU tests exercise FlexAttention."""

    def forward(self, q, k, v, attention_masks, enable_gqa, scale):
        qidx = torch.arange(q.shape[1])[:, None]
        kidx = torch.arange(k.shape[1])
        mask = attention_masks.mask_mod(0, 0, qidx, kidx)
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=mask,
            scale=scale,
            enable_gqa=enable_gqa,
        ).transpose(1, 2)


class Source:
    def __init__(self, arrays, rank, dp):
        self.arrays, self.rank, self.dp = arrays, rank, dp
        self.dataset = self

    def set_batch_shape(self, *, seq_len, microbatch_size):
        self.size = seq_len
        assert microbatch_size == 1

    def __iter__(self):
        for i in range(self.rank, 4, self.dp):
            x, pos, y = [
                torch.tensor(self.arrays[k][i : i + 1, : self.size])
                for k in ("input", "positions", "labels")
            ]
            yield dict(input=x, positions=pos), y

    def state_dict(self):
        return dict(dp_rank=self.rank)

    def load_state_dict(self, state):
        assert state == self.state_dict()


def compare(path, device, dp, cp, replicas):
    rank = dist.get_rank()
    torch.manual_seed(17)
    c = dict(
        dp_shard=dp // replicas,
        dp_replicate=replicas,
        context_parallel_degree=cp,
        micro_bs=1,
        activation_checkpoint="full",
        clip=1.0,
        peak_lr=2e-5,
        weight_decay=0.1,
        betas=[0.9, 0.95],
        eps=1e-8,
    )

    def build():
        model = smollm3_config(tiny(), 2e6, 512).build()
        model.init_states()
        if device.type == "cpu":
            for layer in model.layers.values():
                layer.attention.inner_attention = CpuAttention()
        model = model.to(device)
        # Build RoPE cache on target device so fresh and restored runs use identical libm trig.
        model.update_rope_theta(2e6)
        model = parallelize(model, c, device, fp32=True)
        opt = adam(model, c, device)
        return model, opt

    model, opt = build()
    rng = np.random.default_rng(123)
    ids = rng.integers(0, 128, (4, 513))
    positions = np.tile(np.arange(512), (4, 1))
    positions[:, 141:] -= 141
    labels = ids[:, 1:].copy()
    labels[:, 140] = -100
    labels[1, 53] = -100
    arrays = dict(input=ids[:, :-1], positions=positions, labels=labels)
    artifact = object.__new__(FrozenValidationArtifact)
    artifact.arrays = arrays
    artifact.num_sequences = 4
    artifact.token_budget = int((labels != -100).sum())
    artifact.manifest = dict(sequence_length=512)
    validator = object.__new__(MidTrainValidator)
    validator.artifact, validator.fixed = artifact, 512
    validator.dp, validator.cp, validator.device, validator.fp32 = dp, cp, device, True
    source = Source(arrays, rank // cp, dp)
    plan = Progress([dict(start=0, end=10, batch=4, length=256)], "flops")
    grads = {}

    def inspect(m):
        for i, p in enumerate(bare(m).parameters()):
            g = p.grad
            grads[str(i)] = (g.full_tensor() if hasattr(g, "full_tensor") else g).cpu().clone()

    name = f"dp{dp}-cp{cp}-rep{replicas}"
    manager = MidTrainCheckpointManager(path / name, model, opt, source, name)
    manager.save(dict(step=0, rope_theta=2e6), 0)

    def run_step(m, o, callback=None):
        result = update(m, o, iter(source), source, c, plan.steps[0], device, True, callback)
        result.update(
            validator.validate(m, 1, length=256),
            n_tokens_seen=plan.tokens[1],
            n_flops_seen=plan.flops[1],
        )
        return result

    results = run_step(model, opt, inspect)
    state = dict(step=1, rope_theta=2e6)
    before = hash_state(model, opt, manager.metadata(state))
    manager.save(state, 10)
    bare(model).update_rope_theta(5e6)
    def snapshot_tensors(m, o):
        out = {}
        for kind, values in checkpoint_tensors(m, o).items():
            for k, val in values.items():
                for sub, x in (val if isinstance(val, dict) else {"weight": val}).items():
                    if hasattr(x, "to_local"):
                        x = x.to_local()
                    out[(kind, k, sub)] = x.detach().cpu().clone()
        return out

    second = run_step(model, opt)
    after = hash_state(model, opt, manager.metadata(state))
    after_tensors = snapshot_tensors(model, opt)
    def check_metrics_close(expected, got, label):
        assert expected.keys() == got.keys(), f"{label} keys differ"
        for k, v in expected.items():
            if isinstance(v, int):
                assert v == got[k], f"{label} int mismatch on {k}: expected={v}, got={got[k]}"
            else:
                assert abs(v - got[k]) <= 1e-6 * max(1.0, abs(v)), (
                    f"{label} float mismatch on {k}: expected={v}, got={got[k]}"
                )

    for step in [0, 1]:
        fresh, optimizer = build()
        restored = MidTrainCheckpointManager(path / name, fresh, optimizer, source, name)
        restored.load(path / name / f"step-{step}")
        if step == 0:
            got = run_step(fresh, optimizer)
            check_metrics_close(results, got, "step-0 resume")
        got_before = hash_state(fresh, optimizer, restored.metadata(state))
        assert before == got_before, f"state hash mismatch before transition (step={step})"
        bare(fresh).update_rope_theta(5e6)
        got_second = run_step(fresh, optimizer)
        check_metrics_close(second, got_second, f"step-1 resume (step={step})")
        if device.type == "cpu":
            got_after = hash_state(fresh, optimizer, restored.metadata(state))
            assert after == got_after, f"state hash mismatch after transition (step={step})"
        else:
            got_after_tensors = snapshot_tensors(fresh, optimizer)
            assert got_after_tensors.keys() == after_tensors.keys()
            for key, ref_t in after_tensors.items():
                torch.testing.assert_close(got_after_tensors[key], ref_t, atol=1e-5, rtol=1e-5)
    if rank == 0:
        reference = path / "reference.pt"
        print(name, json.dumps(results), flush=True)
        if dp * cp == 1:
            torch.save((grads, results), reference)
        else:
            ref, metrics = torch.load(reference, weights_only=True)
            assert grads.keys() == ref.keys()
            for key, value in grads.items():
                torch.testing.assert_close(value, ref[key], atol=1e-4, rtol=1e-4)
            for key, v in results.items():
                if isinstance(v, int):
                    assert v == metrics[key]
                else:
                    torch.testing.assert_close(v, metrics[key], atol=1e-4, rtol=1e-4)
            print(
                "maximum gradient error",
                max((ref[k] - g).abs().max().item() for k, g in grads.items()),
                flush=True,
            )
    dist.barrier()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    if args.cpu:
        device = torch.device("cpu")
        dist.init_process_group("gloo")
    else:
        device = setup()
    n = dist.get_world_size()
    for dp, cp, replicas in [(1, 1, 1)] if n == 1 else [(n, 1, n), (n, 1, 1), (n // 2, 2, 1)]:
        compare(args.path, device, dp, cp, replicas)
    dist.destroy_process_group()
