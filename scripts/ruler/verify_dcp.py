"""Integration check only. Compare independently loaded native and HF logits."""

import argparse
import runpy
import sys
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from common import checkpoint_info, write_json
from model_loader import load_dcp
from transformers import AutoConfig, SmolLM3Config

MID = Path(__file__).resolve().parents[1] / "Mid-training"
sys.path.insert(0, str(MID))


@torch.no_grad()
def compare(native, path, config, device, length):
    info = checkpoint_info(path)
    tested = load_dcp(info, config, length, device, torch.float32)
    assert tested.config.max_position_embeddings >= length
    assert tested.config.rope_theta == info["rope_theta"]
    assert tested.config.no_rope_layer_interval == 4
    assert tested.lm_head.weight is tested.model.embed_tokens.weight
    positions = torch.arange(24, device=device)[None]
    tokens = (positions * 37 + 11) % config.vocab_size
    expected = native.eval()(tokens, positions)
    actual = tested(tokens, position_ids=positions, use_cache=False).logits
    print(
        f"{path} FP32 {device} max_abs={(actual - expected).abs().max().item():.9g}, "
        f"bitwise_equal={torch.equal(actual, expected)}",
        flush=True,
    )
    if device == "cpu" and config.vocab_size == 128:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    else:
        # CUDA RMSNorm reduction order can differ between the two backends.
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-4)
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))


def tiny_parity(path, device):
    from smollm3_model import smollm3_config

    cfg = runpy.run_path(str(MID / "tests/test_smollm3_model.py"))["tiny"]()
    model = smollm3_config(cfg, 2e6, 512, backend="sdpa").build()
    model.init_states()
    model = model.to(device)
    model.update_rope_theta(2e6)
    params = dict(model.named_parameters())
    # Use native names for this reference path, independent of the HF conversion.
    reader = dcp.FileSystemReader(path)
    weights = {}
    for key in reader.read_metadata().state_dict_metadata:
        if key.startswith("model."):
            name = key.removeprefix("model.")
            weights[name] = params.pop(name.replace("_checkpoint_wrapped_module.", "")).detach()
    assert not params
    dcp.load({"model": weights}, storage_reader=reader, no_dist=True)
    config = SmolLM3Config(
        **cfg, tie_word_embeddings=True, pad_token_id=None, bos_token_id=None, eos_token_id=1
    )
    compare(model, path, config, device, 512)


def real_parity(folder, path, device):
    from smollm3_model import load_pretrained

    native = load_pretrained(folder, 5e6, 65536, device=device, backend="sdpa")
    assert native.lm_head.weight is native.tok_embeddings.weight
    params = {k: v.detach() for k, v in native.named_parameters()}
    assert "lm_head.weight" not in params and params["tok_embeddings.weight"].shape == (
        128256,
        2048,
    )
    if not path.exists():
        dcp.save({"model": params, "optimizer": {}}, checkpoint_id=path, no_dist=True)
        write_json(
            path / "progress_milestone.json",
            dict(percent=100, midtrain_state=dict(step=0, rope_theta=5e6)),
        )
    info = checkpoint_info(path)
    assert info["step"] == 0 and info["percent"] == 100 and info["rope_theta"] == 5e6
    compare(native, path, AutoConfig.from_pretrained(folder), device, 65536)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", type=Path, required=True)
    parser.add_argument("--base_config", type=Path)
    parser.add_argument("--dcp", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.device != "cpu":
        tiny_parity(args.tiny, "cpu")
    tiny_parity(args.tiny, args.device)
    if args.dcp:
        real_parity(args.base_config, args.dcp, args.device)
