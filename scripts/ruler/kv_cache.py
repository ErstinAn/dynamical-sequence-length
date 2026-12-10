"""Batched greedy decoding with a KV cache for TorchTitan decoders, without changes to the model code.

Each attention layer (GQAttention) computes Q/K/V, applies RoPE with the given positions, then calls
`self.inner_attention(q, k, v, ...)`, a module without parameters. After the checkpoint loads,
`KVCacheDecoder` replaces each `inner_attention` in memory with `CachedAttention`:

- prefill: one sample at a time, the whole prompt in one pass with causal SDPA; its K/V go into
  that sample's row of the cache;
- decode: one new token per sample at that sample's absolute position; its K/V go into the cache at
  that position, and Q attends to the sample's valid cache entries (a padding mask hides the rest).

Everything else (projections, RoPE, norms, FFN or MoE, lm_head) is the model's own code and weights.
`check_against_full_forward` compares the cached path with the model's own forward pass.
"""

import contextlib

import torch
import torch.nn.functional as F
from torch import nn


class CachedAttention(nn.Module):
    """Drop-in for inner_attention. Inputs and output are (batch, length, heads, head_dim)."""

    def __init__(self, state):
        super().__init__()
        self.state = state
        self.k = self.v = None

    def forward(self, q, k, v, *, attention_masks=None, scale=None, enable_gqa=False, **kwargs):
        s = self.state
        if self.k is None:
            shape = (s["batch"], s["max_len"], k.shape[2], k.shape[3])
            # zeros, not empty: masked slots get weight 0, but 0 * NaN from stale memory is NaN
            self.k = torch.zeros(shape, dtype=k.dtype, device=k.device)
            self.v = torch.zeros(shape, dtype=v.dtype, device=v.device)
        if s["mode"] == "prefill":  # one sample, positions 0..L-1
            row, length = s["row"], q.shape[1]
            self.k[row, :length] = k[0]
            self.v[row, :length] = v[0]
            out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                                 v.transpose(1, 2), is_causal=True, scale=scale,
                                                 enable_gqa=enable_gqa)
            return out.transpose(1, 2)
        # decode: q, k, v are (B, 1, heads, head_dim); pos is (B,)
        pos, rows = s["pos"], torch.arange(q.shape[0], device=q.device)
        self.k[rows, pos] = k[:, 0]
        self.v[rows, pos] = v[:, 0]
        T = s["max_pos"] + 1
        mask = (torch.arange(T, device=q.device)[None, :] <= pos[:, None])[:, None, None, :]
        out = F.scaled_dot_product_attention(q.transpose(1, 2), self.k[:, :T].transpose(1, 2),
                                             self.v[:, :T].transpose(1, 2), attn_mask=mask,
                                             scale=scale, enable_gqa=enable_gqa)
        return out.transpose(1, 2)

    def reset(self):
        self.k = self.v = None


def attention_modules(model):
    found = [(name, m) for name, m in model.named_modules()
             if hasattr(m, "inner_attention") and hasattr(m, "qkv_linear")]
    if len(found) != len(model.layers):
        raise ValueError(f"found {len(found)} GQAttention modules for {len(model.layers)} layers; "
                         "this model needs its own cache support")
    return found


class KVCacheDecoder:
    def __init__(self, model, max_len, device, eos):
        self.model, self.device, self.eos = model, device, eos
        self.state = {"max_len": max_len, "batch": 1, "mode": "prefill", "row": 0}
        self.attn = attention_modules(model)
        self.original = {name: m.inner_attention for name, m in self.attn}
        self.cached = {name: CachedAttention(self.state) for name, _ in self.attn}
        self.use_cache(True)

    def use_cache(self, flag):
        for name, module in self.attn:
            module.inner_attention = self.cached[name] if flag else self.original[name]

    @contextlib.contextmanager
    def original_attention(self):
        self.use_cache(False)
        try:
            yield
        finally:
            self.use_cache(True)

    def _forward_last(self, tokens, positions):
        """Logits of the last position of each row. tokens, positions: (B, L)."""
        self.model._skip_lm_head = True
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.model(tokens, positions=positions, attention_masks=None)
            return self.model.lm_head(h[:, -1]).float()

    @torch.no_grad()
    def generate(self, prompts, max_new_tokens, return_logits=False):
        """Greedy decoding for a batch of prompts (lists of token ids).

        Returns one (token ids, stopped_on_eos) pair per prompt, plus per-step logits if asked.
        """
        B, lengths = len(prompts), [len(p) for p in prompts]
        if max(lengths) + max_new_tokens > self.state["max_len"]:
            raise ValueError(f"prompt {max(lengths)} + {max_new_tokens} > {self.state['max_len']}")
        for cached in self.cached.values():
            cached.reset()
        self.state.update(batch=B, mode="prefill")
        first = []
        for row, ids in enumerate(prompts):
            self.state["row"] = row
            tokens = torch.tensor([ids], dtype=torch.long, device=self.device)
            positions = torch.arange(len(ids), device=self.device).unsqueeze(0)
            first.append(self._forward_last(tokens, positions)[0])
        logits = torch.stack(first)
        all_logits = [logits]
        out = [[] for _ in range(B)]
        done = [False] * B
        pos = torch.tensor(lengths, device=self.device)
        self.state["mode"] = "decode"
        for step in range(max_new_tokens):
            next_ids = logits.argmax(-1)
            for b, t in enumerate(next_ids.tolist()):
                if not done[b]:
                    if t == self.eos:
                        done[b] = True
                    else:
                        out[b].append(t)
            if all(done) or step == max_new_tokens - 1:
                break
            self.state.update(pos=pos, max_pos=int(pos.max()))
            logits = self._forward_last(next_ids[:, None], pos[:, None])
            all_logits.append(logits)
            pos = pos + 1
        for cached in self.cached.values():
            cached.reset()  # free the cache between batches
        results = [(o, d) for o, d in zip(out, done)]
        return (results, all_logits) if return_logits else results

    @torch.no_grad()
    def full_forward_logits(self, ids):
        """Logits at every position from the model's own attention backend (no cache)."""
        positions = torch.arange(len(ids), device=self.device).unsqueeze(0)
        tokens = torch.tensor([ids], dtype=torch.long, device=self.device)
        with self.original_attention(), torch.autocast("cuda", dtype=torch.bfloat16):
            masks = self.model.get_attention_masks(positions=positions)
            self.model._skip_lm_head = True
            h = self.model(tokens, positions=positions, attention_masks=masks)
            return self.model.lm_head(h[0]).float()


@torch.no_grad()
def check_against_full_forward(decoder, prompt_ids, steps=8):
    """Decode a batch of two prompts of different length (prompt and its first 70%) with the cache,
    then recompute each generated sequence with the model's own forward pass.

    Returns the largest logit difference, whether the greedy choices agree at every step, and the
    largest gap between the full-forward best logit and the full-forward logit of the cached choice.
    """
    prompts = [list(prompt_ids), list(prompt_ids[: int(len(prompt_ids) * 0.7)])]
    results, logits = decoder.generate(prompts, steps, return_logits=True)
    diff, scale, agree, gap = 0.0, 0.0, True, 0.0
    for b, (prompt, (out, _)) in enumerate(zip(prompts, results)):
        n_steps = min(len(logits), len(out) + 1)
        full = decoder.full_forward_logits(prompt + out)
        ref = full[len(prompt) - 1: len(prompt) - 1 + n_steps]
        got = torch.stack([logits[i][b] for i in range(n_steps)])
        d = (ref - got).abs().max().item()
        diff = max(diff, d) if d == d and torch.isfinite(got).all() else float("inf")
        scale = max(scale, ref.abs().max().item())
        chosen = got.argmax(-1, keepdim=True)
        agree = agree and bool((ref.argmax(-1) == chosen[:, 0]).all())
        # how far the cached choice is below the best full-forward logit (0 when argmax agrees;
        # small when the two paths only break a bf16 near-tie differently)
        gap = max(gap, (ref.max(-1).values - ref.gather(-1, chosen)[:, 0]).max().item())
    return {"prompt_tokens": [len(p) for p in prompts], "steps": len(logits),
            "max_abs_logit_diff": diff, "max_abs_logit": scale, "argmax_agree": agree, "max_choice_gap": gap}
