"""Native TorchTitan decoder for the SmolLM3 pre-extension checkpoint."""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torchtitan.models.common.attention import ScaledDotProductAttention
from torchtitan.models.common.rope import CosSinRoPE, RoPE
from torchtitan.models.llama3 import Llama3Model, Llama3StateDictAdapter

from torchtitan_dynamic_seq_len.models import model_spec


class NoOpRoPE(RoPE):
    @dataclass(kw_only=True, slots=True)
    class Config(RoPE.Config):
        pass

    def _precompute_cache(self):
        return torch.empty(0)

    def forward(self, query, key, positions=None):
        return query, key


class SmolLM3StateDictAdapter(Llama3StateDictAdapter):
    # CosSinRoPE and the HF checkpoint both pair the first half with the second.
    def _permute(self, w, *args):
        return w

    _reverse_permute = _permute

    def _validate_hf_rope_config(self, expected_rope_cls):
        for layer in self.model_config.layers:
            if not isinstance(layer.attention.rope, (CosSinRoPE.Config, NoOpRoPE.Config)):
                raise ValueError("Expected half-split RoPE or NoPE")

    def from_hf(self, state_dict):
        if "lm_head.weight" in state_dict and not torch.equal(
            state_dict["model.embed_tokens.weight"], state_dict["lm_head.weight"]
        ):
            raise ValueError("Expected tied embeddings")
        return super().from_hf(dict(state_dict))


class SmolLM3(Llama3Model):
    @dataclass(kw_only=True, slots=True)
    class Config(Llama3Model.Config):
        pass

    def update_rope_theta(self, new_theta):
        if new_theta <= 0:
            raise ValueError("Invalid rotary base")
        for idx, layer in self.layers.items():
            rope = layer.attention.rope
            if isinstance(rope, CosSinRoPE):
                rope.config = replace(rope.config, theta=float(new_theta))
                layer_config = self.config.layers[int(idx)]
                layer_config.attention.rope = rope.config
                rope._init_self_buffers()

    def forward(self, tokens, positions=None, attention_masks=None, labels=None, chunk=512):
        if labels is None:
            return super().forward(tokens, positions, attention_masks)
        # Keep the tied head inside the root FSDP forward. Checkpoint only one
        # vocabulary tile at a time so no (batch, length, vocab) tensor survives.
        h = self.tok_embeddings(tokens)
        if torch.is_autocast_enabled(h.device.type):
            h = h.to(torch.get_autocast_dtype(h.device.type))
        for layer in self.layers.values():
            h = layer(h, attention_masks, positions)
        hidden = self.norm(h).flatten(0, 1)

        def tile(x, y):
            return F.cross_entropy(self.lm_head(x).float(), y, reduction="sum")

        loss = hidden.new_zeros((), dtype=torch.float32)
        for x, y in zip(hidden.split(chunk), labels.flatten().split(chunk), strict=True):
            loss = loss + (
                checkpoint(tile, x, y, use_reentrant=False, preserve_rng_state=False)
                if self.training
                else tile(x, y)
            )
        return loss


def smollm3_config(hf, rope_theta=None, max_seq_len=None, backend="flex"):
    if hf["model_type"] != "smollm3" or not hf.get("tie_word_embeddings", True):
        raise ValueError("Expected tied SmolLM3")
    n = hf["num_hidden_layers"]
    interval = hf.get("no_rope_layer_interval", 4)
    flags = hf.get("no_rope_layers") or [int((i + 1) % interval != 0) for i in range(n)]
    if len(flags) != n or any(x not in (0, 1) for x in flags):
        raise ValueError("Invalid NoPE pattern")
    base = model_spec(dict(hf, model_type="llama", tie_word_embeddings=True), backend="flex").model
    for layer, flag in zip(base.layers, flags, strict=True):
        cls = CosSinRoPE if flag else NoOpRoPE
        layer.attention.rope = cls.Config(
            dim=base.dim // hf["num_attention_heads"],
            max_seq_len=max_seq_len or hf["max_position_embeddings"],
            theta=float(rope_theta or hf["rope_theta"]),
        )
        if backend == "sdpa":
            layer.attention.inner_attention = ScaledDotProductAttention.Config()
        elif backend != "flex":
            raise ValueError("Expected flex or test-only sdpa")
    return SmolLM3.Config(
        dim=base.dim,
        vocab_size=base.vocab_size,
        layers=base.layers,
        tok_embeddings=base.tok_embeddings,
        lm_head=base.lm_head,
        norm=base.norm,
        enable_weight_tying=True,
    )


def load_pretrained(
    folder, theta, max_seq_len=65536, device="cpu", backend="flex", dtype=torch.float32
):
    folder = Path(folder)
    hf = json.loads((folder / "config.json").read_text())
    config = smollm3_config(hf, theta, max_seq_len, backend)
    with torch.device("meta"):
        model = config.build()
    adapter = SmolLM3StateDictAdapter(config, str(folder))
    weights = {}
    for file in sorted(folder.glob("model*.safetensors")):
        weights.update(load_file(str(file)))
    native = adapter.from_hf(weights)
    # Assign once per distinct parameter, retaining aliases even after conversion.
    native.pop("lm_head.weight")
    mapped = {k: v.to(device=device, dtype=dtype) for k, v in native.items()}
    mapped["lm_head.weight"] = mapped["tok_embeddings.weight"]
    model.load_state_dict(mapped, assign=True, strict=True)
    model.lm_head.weight = model.tok_embeddings.weight
    for layer in model.layers.values():
        layer.attention.rope._init_self_buffers(buffer_device=torch.device(device))
    return model
