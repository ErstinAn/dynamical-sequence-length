"""Fast fresh-process trainer test on a small CPU decoder and a deterministic data stream."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import conftest  # noqa: F401
import midtrain_trainer as trainer
import numpy as np
import torch
import torch.distributed as dist
from distributed import CpuAttention
from midtrain_progress import Progress
from run_smoke import configure, history
from smollm3_model import smollm3_config
from test_smollm3_model import tiny


class Stream:
    def __init__(self, *args):
        self.dataset = self
        self.cursor = 0

    def set_batch_shape(self, seq_len, microbatch_size):
        self.shape = microbatch_size, seq_len

    def __iter__(self):
        while True:
            b, s = self.shape
            tokens = torch.arange(self.cursor, self.cursor + b * s).reshape(b, s)
            self.cursor += b * s
            yield (
                dict(input=tokens % 128, positions=torch.arange(s).expand(b, s)),
                (tokens + 1) % 128,
            )

    def state_dict(self):
        return dict(cursor=self.cursor)

    def load_state_dict(self, state):
        self.cursor = state["cursor"]


class Validator(trainer.MidTrainValidator):
    def __init__(self, root, dp, cp, device):
        self.dp, self.cp, self.device, self.fixed, self.fp32 = dp, cp, device, 32, False
        artifact = object.__new__(trainer.FrozenValidationArtifact)
        self.artifact = artifact
        x = np.arange(32)[None]
        artifact.arrays = dict(input=x, labels=x + 1, positions=x)
        artifact.manifest = dict(sequence_length=32)
        artifact.num_sequences = 1
        artifact.token_budget = 32


def execute(root, start):
    control = root / "control"
    out = control if start < 0 else root / f"resume-{start}"
    out.mkdir()

    def setup():
        torch.manual_seed(777)
        dist.init_process_group("gloo", init_method=(out / "group").as_uri(), rank=0, world_size=1)
        return torch.device("cpu")

    def model(*args, **kwargs):
        net = smollm3_config(tiny(), 2e6, 32).build()
        net.init_states()
        for layer in net.layers.values():
            layer.attention.inner_attention = CpuAttention()
        return net

    trainer.setup = setup
    trainer.load_pretrained = model
    trainer.loader = Stream
    trainer.MidTrainValidator = Validator
    c, _, _ = configure("baseline", "disabled")
    c.update(dp_shard=1, bundle=str(root), compare_steps=[20])
    plan = Progress(
        [dict(start=0, end=10, length=16, batch=2), dict(start=10, end=20, length=32, batch=1)],
        "tokens",
    )
    trainer.train(
        c,
        plan,
        SimpleNamespace(
            output=out,
            stop=20,
            replay=start >= 0,
            resume=control / "checkpoints" / f"step-{start}" if start >= 0 else None,
        ),
    )
    if start >= 0:
        assert history(out) == {k: v for k, v in history(control).items() if k > start}
        assert (out / "state-20-0.sha256").read_bytes() == (
            control / "state-20-0.sha256"
        ).read_bytes()
        print(f"Exact fresh process replay from {start} through 20")
    else:
        m = history(out)
        assert m[10]["rope_theta"] == 2e6 and m[11]["rope_theta"] == 5e6
        assert len(list((out / "checkpoints").glob("*/progress_milestone.json"))) == 11


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--start", type=int)
    args = ap.parse_args()
    if args.start is None:
        args.root.mkdir(parents=True)
        (args.root / "bundle.json").write_text(json.dumps({"fixture": "tiny"}))
        for start in [-1, 0, 8, 10, 12]:
            subprocess.run(
                [sys.executable, __file__, str(args.root), "--start", str(start)], check=True
            )
    else:
        execute(args.root.resolve(), args.start)
