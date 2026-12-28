import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
from midtrain_progress import C1, C2, PARAMETERS, H, Progress, cost, lr_factors
from midtrain_trainer import (
    MidTrainCheckpointManager,
    MidTrainValidator,
    adam,
    hash_state,
    loader,
    packed_mask,
)
from prepare_prolong_data import ASSETS, DEMO, compare_tokenizers, documents, records
from smollm3_model import smollm3_config
from test_smollm3_model import tiny
from torchtitan.components.lr_scheduler import LRSchedulersContainer
from train_midtrain import read_plan, validate_dynamic

ROOT = Path(__file__).resolve().parents[1]


T_OFFICIAL = 8000
BT_OFFICIAL = 8000 * 2097152
BF_OFFICIAL = 4000 * 64 * cost(32768) + 4000 * 32 * cost(65536)
EXPECTED_CONFIGS = {
    "track1_baseline.yaml",
    "track1_sl_only.yaml",
    "track1_joint.yaml",
    "track1_fixed_tps.yaml",
    "track2_baseline.yaml",
    "track2_sl_only.yaml",
    "track2_joint.yaml",
    "track2_fixed_tps.yaml",
}


def test_exact_lr():
    for n, mode in [(T_OFFICIAL, "single_cosine"), (T_OFFICIAL // 2, "two_stage_cosine")]:
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
        scheduler = LRSchedulersContainer.Config(
            warmup_steps=n // 20, decay_type="cosine", decay_ratio=0.95
        ).build(optimizers=[opt], training_steps=n)
        f = lr_factors(T_OFFICIAL, mode)
        assert min(f) > 0
        actual = []
        for _ in range(n):
            actual.append(opt.param_groups[0]["lr"])
            opt.step()
            scheduler.step()
        assert actual * (T_OFFICIAL // n) == f


def test_plans():
    assert (C1, C2, PARAMETERS) == (18450210816, 516096, 3075098624)
    files = sorted((ROOT / "configs").glob("*.yaml"))
    scheds = sorted((ROOT / "schedules").glob("*.json"))
    assert {p.name for p in files} == EXPECTED_CONFIGS
    assert {p.stem for p in scheds} == {p.stem for p in files}
    for path in files:
        c, p = read_plan(path)
        assert c["seed"] == 123
        assert len(p.steps) == T_OFFICIAL
        assert len(p.milestones) == 10 and max(p.milestones) == T_OFFICIAL
        assert list(p.milestones.values()) == [10 * k for k in range(1, 11)]
        assert validate_dynamic(c, p) == 16
        assert p.flops[-1] <= BF_OFFICIAL
        assert p.tokens[-1] <= 31_000_000_000
        if "baseline" in path.name:
            assert p.flops[-1] == BF_OFFICIAL and p.tokens[-1] == BT_OFFICIAL
            for cp in (2, 4):
                c_cp = dict(c, context_parallel_degree=cp)
                assert validate_dynamic(c_cp, p) == cp * 16
            with pytest.raises(ValueError):
                validate_dynamic(dict(c, dp_shard=32, context_parallel_degree=1), p)
    with pytest.raises(ValueError):
        Progress([dict(start=0, end=20, length=H, batch=4)], "tokens", 10)


def test_mask():
    p = torch.arange(1024)[None].repeat(2, 1)
    p[0, 40:] -= 40
    p[1, 667:] -= 667
    mask = packed_mask(p, 512, 512)
    idx = torch.arange(1024)
    expected = (idx[512:, None] >= idx) & (idx >= idx[512:, None] - p[:, 512:, None])
    for b in range(2):
        ref = mask.mask_mod(b, 0, idx[512:, None] - 512, idx)
        assert torch.equal(ref, expected[b])
    for b in range(2):
        for q in range(4):
            for k in range(8):
                tile = expected[b, 128 * q : 128 * (q + 1), 128 * k : 128 * (k + 1)]
                if tile.all():
                    assert k in mask.full_kv_indices[b, 0, q, : mask.full_kv_num_blocks[b, 0, q]]
                elif tile.any():
                    assert k in mask.kv_indices[b, 0, q, : mask.kv_num_blocks[b, 0, q]]


@pytest.mark.skipif(not (ASSETS / "bundle").exists(), reason="Requires real ProLong bundle")
def test_data():
    from collections import Counter

    root = ASSETS / "bundle"
    check = compare_tokenizers(root / "model", ASSETS / "llama3.json")
    assert len(check["special_differences"]) == 251
    counts = Counter()
    for domain in DEMO:
        folder = ASSETS / "mds" / domain
        entry = json.loads((folder / "index.json").read_text())["shards"][0]
        for ids, idx in records(folder / entry["raw_data"]["basename"], entry):
            assert len(list(documents(ids, idx, counts))) == len(idx)
    assert counts == {128000: 16542, 128001: 16082}
    source = loader(root, 0, 4)
    source.set_batch_shape(seq_len=4096, microbatch_size=2)
    batch = next(iter(source))
    assert batch[1].shape == (2, 4096)
    artifact = MidTrainValidator(root, 4, 1, torch.device("cpu")).artifact
    for length in [H, 32768, 44800]:
        seen = []
        for rank in range(4):
            for _, labels in artifact.aligned_batches(
                length, dp_world_size=4, dp_rank=rank, local_batch_size=1
            ):
                seen.extend(labels[labels != -100].tolist())
        y = artifact.arrays["labels"]
        assert np.array_equal(seen, y[y != -100])


def test_checkpoint(tmp_path):
    from types import SimpleNamespace

    class Cursor:
        value = 0

        def state_dict(self):
            return {"value": self.value}

        def load_state_dict(self, data):
            self.value = data["value"]

    dist.init_process_group("gloo", rank=0, world_size=1, init_method=(tmp_path / "group").as_uri())

    def make():
        model = smollm3_config(tiny(), 2e6, 64, "sdpa").build()
        model.init_states()
        opt = adam(
            model,
            dict(peak_lr=2e-5, weight_decay=0.1, eps=1e-8, betas=[0.9, 0.95]),
            torch.device("cpu"),
        )
        return MidTrainCheckpointManager(
            tmp_path, model, opt, SimpleNamespace(dataset=Cursor()), "test"
        )

    try:
        manager = make()
        for i in range(11):
            if i:
                if i == 6:
                    manager.opt.state.clear()
                    manager.model.update_rope_theta(5e6)
                manager.opt.zero_grad()
                manager.model(torch.arange(8)[None]).mean().backward()
                manager.opt.step()
            manager.source.dataset.value = i
            state = dict(
                step=i,
                stage_index=int(i > 5),
                rope_theta=5e6 if i > 5 else 2e6,
                n_flops_seen=BF_OFFICIAL * i,
            )
            manager.save(state, 10 * i)
            other = make()
            restored = other.load(tmp_path / f"step-{i}")
            assert hash_state(other.model, other.opt, other.metadata(restored)) == hash_state(
                manager.model, manager.opt, manager.metadata(state)
            )
    finally:
        dist.destroy_process_group()
