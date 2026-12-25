"""Build native TorchTitan decoders from the paired HF config, without remote code."""

from torchtitan.models import llama3, qwen3
from torchtitan.models.common import ComplexRoPE, CosSinRoPE, Embedding, Linear, RMSNorm
from torchtitan.protocols.model_spec import ModelSpec


def model_spec(hf, backend="varlen"):
    family = hf["model_type"]
    if family not in ("llama", "qwen3"):
        raise ValueError(f"Unsupported model_type {family}. Expected dense llama or qwen3.")
    if (
        hf.get("hidden_act", "silu") != "silu"
        or hf.get("attention_bias")
        or hf.get("mlp_bias")
        or hf.get("use_sliding_window")
        or hf.get("attention_dropout")
        or hf.get("quantization_config")
        or hf.get("rope_interleaved")
        or hf.get("partial_rotary_factor", 1) != 1
    ):
        raise ValueError("Expected unquantized, bias-free SiLU decoder with full rotary attention")
    if (
        hf.get("rope_parameters")
        or hf.get("sliding_window")
        or any(kind != "full_attention" for kind in (hf.get("layer_types") or []))
    ):
        raise ValueError("Expected standard RoPE fields and full attention in every layer")
    dim, heads = hf["hidden_size"], hf["num_attention_heads"]
    head_dim = hf.get("head_dim") or dim // heads
    vocab = hf["vocab_size"]
    tied = hf.get("tie_word_embeddings", False)
    eps = hf["rms_norm_eps"]
    if family == "llama" and dim != heads * head_dim:
        raise ValueError("This Llama implementation requires equal attention and hidden dimensions")
    if backend not in ("varlen", "flex"):
        raise ValueError("Packed data requires varlen or flex document attention")
    scaling = hf.get("rope_scaling") or {}
    rope_args = dict(
        dim=head_dim,
        max_seq_len=hf["max_position_embeddings"],
        theta=float(hf.get("rope_theta", 10000)),
    )
    if scaling:
        kind = scaling.get("rope_type", scaling.get("type"))
        if kind == "llama3" and family == "llama":
            rope_args.update(
                scaling="llama",
                scaling_factor=scaling["factor"],
                low_freq_factor=scaling["low_freq_factor"],
                high_freq_factor=scaling["high_freq_factor"],
                original_max_position_embeddings=scaling["original_max_position_embeddings"],
            )
        elif kind != "default":
            raise ValueError(f"Unsupported RoPE scaling: {kind}")
    kwargs = dict(
        n_layers=hf["num_hidden_layers"],
        dim=dim,
        n_heads=heads,
        n_kv_heads=hf.get("num_key_value_heads", heads),
        hidden_dim=hf["intermediate_size"],
        fuse_qkv=False,
        attn_backend=backend,
    )
    if family == "llama":
        module = llama3
        cls = module.Llama3Model
        layers = module._build_llama3_layers(rope=ComplexRoPE.Config(**rope_args), **kwargs)
        parallelize, adapter = module.parallelize_llama, module.Llama3StateDictAdapter
    else:
        module = qwen3
        cls = module.Qwen3Model
        layers = module._build_qwen3_layers(
            rope=CosSinRoPE.Config(**rope_args), head_dim=head_dim, **kwargs
        )
        parallelize, adapter = module.parallelize_qwen3, module.Qwen3StateDictAdapter
    for layer in layers:
        layer.attention_norm.eps = layer.ffn_norm.eps = eps
        if layer.attention.qk_norm is not None:
            layer.attention.qk_norm.eps = eps
    model = cls.Config(
        vocab_size=vocab,
        dim=dim,
        enable_weight_tying=tied,
        layers=layers,
        norm=RMSNorm.Config(normalized_shape=dim, eps=eps, param_init=module._NORM_INIT),
        tok_embeddings=Embedding.Config(
            num_embeddings=vocab,
            embedding_dim=dim,
            param_init=module._EMBEDDING_SKIP_INIT if tied else module._EMBEDDING_INIT,
        ),
        lm_head=Linear.Config(
            in_features=dim, out_features=vocab, param_init=module._output_linear_init(dim)
        ),
    )
    return ModelSpec(
        name="llama3" if family == "llama" else "qwen3",
        flavor="portable",
        model=model,
        parallelize_fn=parallelize,
        pipelining_fn=module.pipeline_llm,
        post_optimizer_build_fn=None,
        state_dict_adapter=adapter,
    )
