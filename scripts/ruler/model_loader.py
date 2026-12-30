"""HF inference and direct SmolLM3 Mid-training DCP import. No TorchTitan dependency."""

import re
import warnings
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from common import MODEL, checkpoint_info, digest, load_tokenizer
from transformers import AutoConfig, AutoModelForCausalLM

PROJECTIONS = {
    "attention.qkv_linear.wq": "self_attn.q_proj",
    "attention.qkv_linear.wk": "self_attn.k_proj",
    "attention.qkv_linear.wv": "self_attn.v_proj",
    "attention.wo": "self_attn.o_proj",
    "feed_forward.w1": "mlp.gate_proj",
    "feed_forward.w2": "mlp.down_proj",
    "feed_forward.w3": "mlp.up_proj",
    "attention_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
}


def hf_key(name):
    name = name.replace("_checkpoint_wrapped_module.", "")
    if name == "tok_embeddings.weight":
        return "model.embed_tokens.weight"
    if name == "norm.weight":
        return "model.norm.weight"
    match = re.fullmatch(r"layers\.(\d+)\.(.+)\.weight", name)
    if not match or match[2] not in PROJECTIONS:
        raise ValueError(f"Unexpected Mid-training weight {name}")
    # Both implementations use half-split rotary pairs, so Q/K require no permutation.
    return f"model.layers.{match[1]}.{PROJECTIONS[match[2]]}.weight"


def load_dcp(info, config, requested, device, dtype):
    if config.model_type != "smollm3" or not config.tie_word_embeddings:
        raise ValueError("Expected a tied SmolLM3 base configuration")
    config.rope_theta = float(info["rope_theta"])
    config.max_position_embeddings = max(config.max_position_embeddings, requested)
    config.no_rope_layer_interval = 4
    config.no_rope_layers = [int((i + 1) % 4 != 0) for i in range(config.num_hidden_layers)]
    with torch.device(device):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype, attn_implementation="sdpa")
    reader = dcp.FileSystemReader(info["ckpt_path"])
    targets = model.state_dict()
    targets.pop("lm_head.weight")
    tensors = {}
    for key, meta in reader.read_metadata().state_dict_metadata.items():
        if key.startswith("model."):
            name = key.removeprefix("model.")
            param = targets.pop(hf_key(name))
            if meta.size != param.size():
                raise ValueError(f"{key} shape {meta.size} differs from {param.size()}")
            tensors[name] = param
    if targets:
        raise ValueError(f"Missing DCP weights {list(targets)}")
    dcp.load({"model": tensors}, storage_reader=reader, no_dist=True)
    model.tie_weights()
    embed = model.model.embed_tokens.weight
    head = model.lm_head.weight
    if head.data_ptr() != embed.data_ptr() or not torch.equal(head, embed):
        raise RuntimeError("Cannot restore tied SmolLM3 output weights")
    return model.eval()


def load_model(
    source,
    requested=0,
    base_config=None,
    max_position_embeddings=None,
    device="cuda",
    dtype=torch.bfloat16,
    tokenizer=None,
):
    info = checkpoint_info(source)
    source = info["ckpt_path"]
    if info["ckpt_format"] == "midtrain_dcp":
        base = base_config or next(
            (p for p in [Path(source), Path(source).parent] if (p / "config.json").is_file()), MODEL
        )
        config = AutoConfig.from_pretrained(base)
        model = load_dcp(info, config, max(requested, max_position_embeddings or 0), device, dtype)
        tok_source = tokenizer or (
            base
            if not Path(base).exists() or (Path(base) / "tokenizer_config.json").exists()
            else MODEL
        )
    else:
        config = AutoConfig.from_pretrained(source)
        if max_position_embeddings is not None:
            config.max_position_embeddings = max_position_embeddings
        kwargs = dict(config=config, dtype=dtype, device_map={"": device})
        try:
            model = AutoModelForCausalLM.from_pretrained(
                source, attn_implementation="sdpa", **kwargs
            )
        except (ValueError, ImportError) as exc:
            if "sdpa" not in str(exc).lower() and "attention" not in str(exc).lower():
                raise
            warnings.warn(f"SDPA unavailable, using the model default ({exc})", stacklevel=2)
            model = AutoModelForCausalLM.from_pretrained(source, **kwargs)
        tok_source = tokenizer or source
    tok = load_tokenizer(tok_source)
    info.update(
        rope_theta=getattr(model.config, "rope_theta", None),
        max_position_embeddings=getattr(model.config, "max_position_embeddings", None),
        model_revision=getattr(model.config, "_commit_hash", None),
        tokenizer=str(tok_source),
        dtype=str(dtype),
        model_config_sha256=digest(model.config.to_dict()),
    )
    return model.eval(), tok, info
