"""scaled_dot_product_attention written out by hand

From torch-tour core/23, Attention and transformers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t23_attention.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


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


def sdpa_by_hand(
    query_len: int = 4,
    key_len: int = 6,
    heads: int = 2,
    kv_heads: int = 2,
    head_dim: int = 8,
    mask: str = "none",
    is_causal: bool = False,
    scale: float = 0.0,
    dropout_p: float = 0.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Every argument of F.scaled_dot_product_attention, reproduced with plain tensor ops.

    `mask` is "none", "bool" (the last two keys are hidden, as padding would be)
    or "additive" (a penalty that grows with the distance between positions,
    which softens attention instead of forbidding it). `kv_heads` below `heads`
    turns on grouped-query attention (`enable_gqa=True`). `scale=0` means the
    default 1/sqrt(head_dim).
    """
    g = torch.Generator().manual_seed(seed)
    if heads % kv_heads:
        raise Unavailable(f"heads ({heads}) must be a multiple of kv_heads ({kv_heads}).")
    q = torch.randn(1, heads, query_len, head_dim, generator=g)
    k = torch.randn(1, kv_heads, key_len, head_dim, generator=g)
    v = torch.randn(1, kv_heads, key_len, head_dim, generator=g)
    attn_mask = None
    if mask == "bool":
        attn_mask = torch.ones(query_len, key_len, dtype=torch.bool)
        attn_mask[:, -2:] = False
    elif mask == "additive":
        i = torch.arange(query_len).view(-1, 1)
        j = torch.arange(key_len).view(1, -1)
        attn_mask = -0.5 * (i - j).abs().float()
    if is_causal and attn_mask is not None:
        # The function refuses both at once; fold the causal part into the mask.
        attn_mask = None
        mask = "none (is_causal cannot be combined with attn_mask)"
    kwargs: dict[str, Any] = {
        "attn_mask": attn_mask,
        "dropout_p": dropout_p,
        "is_causal": is_causal,
        "scale": scale or None,
        "enable_gqa": kv_heads != heads,
    }
    # Dropout draws from the global RNG; seed it identically before both calls.
    torch.manual_seed(seed)
    fused = F.scaled_dot_product_attention(q, k, v, **kwargs)
    torch.manual_seed(seed)
    mine, weights = attention_by_hand(q, k, v, **kwargs)
    facts: dict[str, Any] = {
        "query / key / value shapes": [tuple(q.shape), tuple(k.shape), tuple(v.shape)],
        "output shape (batch, heads, query_len, head_dim)": tuple(fused.shape),
        "mask": mask,
        "scale used": scale or 1 / math.sqrt(head_dim),
        "enable_gqa": kwargs["enable_gqa"],
        "by hand == F.scaled_dot_product_attention": bool(torch.allclose(mine, fused, atol=1e-5)),
        "max difference": float((mine - fused).abs().max()),
        # Without dropout every row of weights is a probability distribution.
        # Dropout zeroes some entries and scales the rest by 1/(1-p).
        "row sums of the weights": [round(float(s), 4) for s in weights[0, 0].sum(-1)],
    }
    if dropout_p > 0:
        # Matching dropout needs the kernel to draw its random mask exactly as
        # F.dropout does. That holds for the math kernel this CPU build uses with
        # dropout, but it is an implementation detail, not a promise.
        facts["note"] = "dropout matched because both draws started from the same seed"
    return {"weights": weights[0].detach(), "facts": facts}


if __name__ == "__main__":
    from pprint import pprint

    pprint(sdpa_by_hand())
