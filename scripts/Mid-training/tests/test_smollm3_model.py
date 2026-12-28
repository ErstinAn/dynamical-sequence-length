import pytest
import torch
from midtrain_progress import PARAMETERS
from prepare_prolong_data import ASSETS
from smollm3_model import NoOpRoPE, SmolLM3StateDictAdapter, load_pretrained, smollm3_config
from torch.nn import functional as F


def tiny():
    return dict(
        model_type="smollm3",
        hidden_size=64,
        num_hidden_layers=4,
        vocab_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        intermediate_size=96,
        rope_theta=50000,
        max_position_embeddings=32,
        no_rope_layer_interval=4,
    )


def reference(w, tokens, pos, theta):
    embed = w["model.embed_tokens.weight"]
    x = F.embedding(tokens, embed)

    def norm(x, key):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w[key + ".weight"]

    for i in range(4):
        root = f"model.layers.{i}."

        def project(y, name):
            return F.linear(y, w[root + name + ".weight"])

        y = norm(x, root + "input_layernorm")
        q, k, v = [
            project(y, "self_attn." + kind + "_proj").view(*tokens.shape, -1, 16).transpose(1, 2)
            for kind in "qkv"
        ]
        if i != 3:
            angles = pos[:, None, :, None] * (1 / theta ** (torch.arange(8) / 8))

            def rotate(t):
                a, b = t.chunk(2, -1)
                return torch.cat(
                    [a * angles.cos() - b * angles.sin(), a * angles.sin() + b * angles.cos()], -1
                )

            q, k = rotate(q), rotate(k)
        scores = q @ k.repeat_interleave(2, 1).transpose(-1, -2) / 4
        mask = torch.ones_like(scores, dtype=torch.bool).triu(1)
        output = scores.masked_fill(mask, -torch.inf).softmax(-1) @ v.repeat_interleave(2, 1)
        x = x + project(output.transpose(1, 2).flatten(2), "self_attn.o_proj")
        y = norm(x, root + "post_attention_layernorm")
        x = x + project(
            F.silu(project(y, "mlp.gate_proj")) * project(y, "mlp.up_proj"), "mlp.down_proj"
        )
    return F.linear(norm(x, "model.norm"), embed)


def test_numerics():
    torch.manual_seed(78)
    config = smollm3_config(tiny(), 2e6, 64, "sdpa")
    model = config.build()
    model.init_states()
    adapter = SmolLM3StateDictAdapter(config, None)
    state = adapter.to_hf(model.state_dict())
    for k, v in adapter.from_hf(state).items():
        torch.testing.assert_close(v, model.state_dict()[k], rtol=0, atol=0)
    assert isinstance(model.layers["3"].attention.rope, NoOpRoPE)
    tokens = torch.randint(0, 128, (2, 24))
    pos = torch.arange(24).expand_as(tokens)
    old = None
    for theta in [2e6, 5e6]:
        model.zero_grad()
        model.update_rope_theta(theta)
        weights = {k: t.detach().clone().requires_grad_() for k, t in state.items()}
        out = model(tokens, pos)
        ref = reference(weights, tokens, pos, theta)
        if old is not None:
            assert not torch.equal(old, out)
        old = out.detach()
        grad = torch.randn_like(ref) * 0.01
        ref.backward(grad)
        out.backward(grad)
        native = adapter.from_hf({k: t.grad for k, t in weights.items()})
        diff = max((v.grad - native[k]).abs().max().item() for k, v in model.named_parameters())
        print(theta, (out - ref).abs().max().item(), diff)
        assert diff < 1e-4 and (out - ref).abs().max() < 1e-4
        torch.testing.assert_close(
            model(tokens, pos, labels=tokens, chunk=7),
            F.cross_entropy(out.flatten(0, 1), tokens.flatten(), reduction="sum"),
        )


@pytest.mark.skipif(not (ASSETS / "bundle/model").exists(), reason="Requires real HF bundle")
def test_real():
    model = load_pretrained(
        ASSETS / "bundle/model", 2e6, 65536, backend="sdpa", dtype=torch.bfloat16
    )
    assert sum(p.numel() for p in model.parameters()) == PARAMETERS
    assert model.lm_head.weight is model.tok_embeddings.weight
    assert [
        int(i) for i, layer in model.layers.items() if isinstance(layer.attention.rope, NoOpRoPE)
    ] == list(range(3, 36, 4))
    assert torch.isfinite(model(torch.arange(8)[None])).all()
