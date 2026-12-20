"""MultiheadAttention: projections, heads and attention maps

From torch-tour core/23, Attention and transformers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t23_attention.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def attention_by_hand(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The reference formula of F.scaled_dot_product_attention, returning the weights too."""
    q_len, k_len = query.size(-2), key.size(-2)
    scale = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    bias = torch.zeros(q_len, k_len, dtype=query.dtype)
    if is_causal:
        # Query i may see keys 0..i: the triangle is anchored at the top left.
        allowed = torch.ones(q_len, k_len, dtype=torch.bool).tril()
        bias = bias.masked_fill(~allowed, float("-inf"))
    if attn_mask is not None:
        # Boolean masks say who may attend (True = keep); float masks are added.
        if attn_mask.dtype == torch.bool:
            bias = bias.masked_fill(~attn_mask, float("-inf"))
        else:
            bias = bias + attn_mask
    if enable_gqa:
        # Grouped-query attention: each key/value head serves a group of query heads.
        groups = query.size(-3) // key.size(-3)
        key = key.repeat_interleave(groups, dim=-3)
        value = value.repeat_interleave(groups, dim=-3)
    scores = query @ key.transpose(-2, -1) * scale + bias
    weights = torch.softmax(scores, dim=-1)
    if dropout_p > 0:
        weights = F.dropout(weights, p=dropout_p)
    return weights @ value, weights


def multihead_attention(
    num_heads: int = 4,
    batch_first: bool = True,
    kdim: int = 0,
    vdim: int = 0,
    add_bias_kv: bool = False,
    add_zero_attn: bool = False,
    average_attn_weights: bool = False,
    padded_keys: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """Cross-attention of 4 queries over 6 keys, recomputed from the layer's own weights.

    `kdim` / `vdim` (0 = same as embed_dim) let keys and values come from a
    source with another feature size; the layer then keeps three separate
    projection matrices instead of one stacked `in_proj_weight`. `add_bias_kv`
    appends one learned key/value to the sequence, `add_zero_attn` one all-zero
    key/value: both give every query somewhere harmless to put its weight.
    """
    torch.manual_seed(seed)
    embed, q_len, k_len, batch = 16, 4, 6, 2
    kdim, vdim = kdim or embed, vdim or embed
    mha = nn.MultiheadAttention(
        embed,
        num_heads,
        batch_first=batch_first,
        kdim=kdim,
        vdim=vdim,
        add_bias_kv=add_bias_kv,
        add_zero_attn=add_zero_attn,
    )
    query = torch.randn(batch, q_len, embed)
    key = torch.randn(batch, k_len, kdim)
    value = torch.randn(batch, k_len, vdim)
    padding = torch.zeros(batch, k_len, dtype=torch.bool)
    if padded_keys:
        padding[1, -padded_keys:] = True

    def layout(t: torch.Tensor) -> torch.Tensor:
        # Without batch_first the layer expects (sequence, batch, features).
        return t if batch_first else t.transpose(0, 1)

    out, weights = mha(
        layout(query),
        layout(key),
        layout(value),
        key_padding_mask=padding,
        average_attn_weights=average_attn_weights,
    )
    out = layout(out)
    _, no_weights = mha(layout(query), layout(key), layout(value), need_weights=False)

    # The same computation from the parameters.
    head_dim = embed // num_heads
    if mha._qkv_same_embed_dim:
        w_q, w_k, w_v = mha.in_proj_weight.chunk(3)
    else:
        w_q, w_k, w_v = mha.q_proj_weight, mha.k_proj_weight, mha.v_proj_weight
    b_q, b_k, b_v = mha.in_proj_bias.chunk(3)
    q, k, v = query @ w_q.T + b_q, key @ w_k.T + b_k, value @ w_v.T + b_v
    keep = ~padding
    key_labels = [f"k{i}" for i in range(k_len)]
    if add_bias_kv:
        k = torch.cat([k, mha.bias_k.expand(batch, 1, embed)], dim=1)
        v = torch.cat([v, mha.bias_v.expand(batch, 1, embed)], dim=1)
        keep = F.pad(keep, (0, 1), value=True)
        key_labels.append("bias_k")

    def heads(t: torch.Tensor) -> torch.Tensor:
        return t.view(batch, -1, num_heads, head_dim).transpose(1, 2)

    k, v, q = heads(k), heads(v), heads(q)
    if add_zero_attn:
        # The zero key is appended after the head split, one per head.
        k = F.pad(k, (0, 0, 0, 1))
        v = F.pad(v, (0, 0, 0, 1))
        keep = F.pad(keep, (0, 1), value=True)
        key_labels.append("zero")
    mixed, by_hand_weights = attention_by_hand(q, k, v, attn_mask=keep[:, None, None, :])
    by_hand = mha.out_proj(mixed.transpose(1, 2).reshape(batch, q_len, embed))

    per_head = (weights[1] if not average_attn_weights else weights[1].unsqueeze(0)).detach()
    facts = {
        "input layout": "(batch, seq, feature)" if batch_first else "(seq, batch, feature)",
        "output shape": tuple(layout(out).shape),
        "weights shape": tuple(weights.shape),
        "weights layout": (
            "(batch, query, key): averaged over heads"
            if average_attn_weights
            else "(batch, heads, query, key)"
        ),
        "need_weights=False returns": repr(no_weights),
        "parameters": {n: tuple(p.shape) for n, p in mha.named_parameters()},
        "by hand == layer": bool(torch.allclose(by_hand, out, atol=1e-5)),
        "by-hand weights == returned weights (batch item 1)": bool(
            torch.allclose(
                by_hand_weights[1].mean(0) if average_attn_weights else by_hand_weights[1],
                weights[1],
                atol=1e-5,
            )
        ),
        # Padding is per batch item: only item 1 had its last keys hidden.
        "weight on padded keys (item 1)": float(
            weights[1][..., k_len - padded_keys : k_len].detach().sum()
        )
        if padded_keys
        else 0.0,
    }
    return {
        "maps": per_head,
        "query_labels": [f"q{i}" for i in range(q_len)],
        "key_labels": key_labels,
        "facts": facts,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(multihead_attention())
