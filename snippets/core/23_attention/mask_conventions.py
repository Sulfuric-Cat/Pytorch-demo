"""Mask conventions: True means keep, or True means block?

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


def mask_conventions(length: int = 5, seed: int = 0) -> dict[str, Any]:
    """The same boolean tensor means opposite things to SDPA and to MultiheadAttention.

    For `F.scaled_dot_product_attention` a boolean True means "may attend".
    For `nn.MultiheadAttention` (and so the Transformer layers) a boolean True
    in `attn_mask` or `key_padding_mask` means "must NOT attend". Float masks are
    added to the scores in both, so -inf blocks and 0 keeps everywhere, which is
    why `generate_square_subsequent_mask` returns floats.
    """
    torch.manual_seed(seed)
    embed = 8
    x = torch.randn(1, length, embed)
    mha = nn.MultiheadAttention(embed, num_heads=1, batch_first=True)
    lower = torch.ones(length, length, dtype=torch.bool).tril()
    causal_float = nn.Transformer.generate_square_subsequent_mask(length)

    # Passing an identity matrix as the values makes the output equal to the
    # attention weights, a trick that works for any mask the function accepts.
    eye = torch.eye(length).expand(1, 1, length, length)
    q = torch.randn(1, 1, length, embed)
    sdpa_bool = F.scaled_dot_product_attention(q, q, eye, attn_mask=lower)[0, 0]
    sdpa_float = F.scaled_dot_product_attention(q, q, eye, attn_mask=causal_float)[0, 0]
    sdpa_causal = F.scaled_dot_product_attention(q, q, eye, is_causal=True)[0, 0]
    with torch.no_grad():
        _, mha_float = mha(x, x, x, attn_mask=causal_float)
        # The SDPA-style mask (True = keep), handed to MultiheadAttention.
        _, mha_same_bool = mha(x, x, x, attn_mask=lower)
        _, mha_inverted = mha(x, x, x, attn_mask=~lower)
        padding = torch.zeros(1, length, dtype=torch.bool)
        padding[0, -2:] = True
        _, mha_padding = mha(x, x, x, key_padding_mask=padding)
        everything_padded = torch.ones(1, length, dtype=torch.bool)
        out_all_padded, _ = mha(x, x, x, key_padding_mask=everything_padded)

    # A row whose keys are all masked has no valid softmax.
    none_allowed = torch.ones(length, length, dtype=torch.bool)
    none_allowed[0] = False
    fused_row = F.scaled_dot_product_attention(q, q, q, attn_mask=none_allowed)[0, 0, 0]
    hand_row = attention_by_hand(q, q, q, attn_mask=none_allowed)[0][0, 0, 0]
    merged, merged_type = mha.merge_masks(causal_float, padding.float(), x)
    maps = {
        "SDPA, bool tril (True = keep)": sdpa_bool,
        "SDPA, is_causal=True": sdpa_causal,
        "MHA, generate_square_subsequent_mask": mha_float[0],
        "MHA, the same bool tril (last row NaN)": mha_same_bool[0].nan_to_num(0.0),
        "MHA, ~tril (True = block)": mha_inverted[0],
        "MHA, key_padding_mask (last 2 True)": mha_padding[0],
    }
    facts = {
        "generate_square_subsequent_mask dtype": str(causal_float.dtype),
        "its values above the diagonal": float(causal_float[0, -1]),
        "SDPA: bool tril == float causal mask == is_causal": bool(
            torch.allclose(sdpa_bool, sdpa_float) and torch.allclose(sdpa_bool, sdpa_causal)
        ),
        "MHA: ~tril == float causal mask": bool(torch.allclose(mha_inverted, mha_float)),
        # MHA reads the SDPA-style mask upside down: each query sees the FUTURE,
        # and the last query sees nothing at all.
        "MHA given tril: last row is NaN": bool(mha_same_bool[0, -1].isnan().all()),
        "MHA with every key padded: output is NaN": bool(out_all_padded.isnan().all()),
        "SDPA, fully masked row: output": fused_row.tolist()[:4],
        "reference formula, fully masked row: output": hand_row.tolist()[:4],
        "merge_masks(attn_mask, key_padding_mask) shape": tuple(merged.shape),
        # 0 = attn_mask only, 1 = key_padding_mask only, 2 = both merged.
        "merge_masks mask type": merged_type,
    }
    return {"maps": {n: m.detach() for n, m in maps.items()}, "facts": facts}


if __name__ == "__main__":
    from pprint import pprint

    pprint(mask_conventions())
