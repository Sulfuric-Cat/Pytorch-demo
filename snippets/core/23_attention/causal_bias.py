"""CausalBias: upper-left and lower-right causal masks

From torch-tour core/23, Attention and transformers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t23_attention.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import CausalBias, CausalVariant, causal_lower_right, causal_upper_left


def causal_bias(query_len: int = 4, key_len: int = 7) -> dict[str, Any]:
    """Two meanings of "causal" when there are fewer queries than keys.

    Upper-left (what `is_causal=True` does) lines query 0 up with key 0.
    Lower-right lines the LAST query up with the last key, which is what
    decoding with a KV cache needs: the new queries are the newest tokens, and
    each may see every cached key plus the new ones up to itself.
    """
    g = torch.Generator().manual_seed(0)
    q = torch.randn(1, 1, query_len, 8, generator=g)
    k = torch.randn(1, 1, key_len, 8, generator=g)
    # Identity values: the output rows are the attention weights.
    eye = torch.eye(key_len).expand(1, 1, key_len, key_len)
    upper, lower = causal_upper_left(query_len, key_len), causal_lower_right(query_len, key_len)
    w_upper = F.scaled_dot_product_attention(q, k, eye, attn_mask=upper)[0, 0]
    w_lower = F.scaled_dot_product_attention(q, k, eye, attn_mask=lower)[0, 0]
    w_flag = F.scaled_dot_product_attention(q, k, eye, is_causal=True)[0, 0]
    shift = key_len - query_len
    explicit = torch.ones(query_len, key_len, dtype=torch.bool).tril(diagonal=shift)
    w_explicit = F.scaled_dot_product_attention(q, k, eye, attn_mask=explicit)[0, 0]
    return {
        "maps": {"causal_upper_left": w_upper, "causal_lower_right": w_lower},
        "facts": {
            "type": type(lower).__name__,
            "is a CausalBias": isinstance(lower, CausalBias),
            "variants": [v.name for v in CausalVariant],
            "upper-left == is_causal=True": bool(torch.allclose(w_upper, w_flag)),
            f"lower-right == bool tril(diagonal={shift})": bool(
                torch.allclose(w_lower, w_explicit, atol=1e-6)
            ),
            "keys visible to each query, upper-left": (w_upper > 0).sum(-1).tolist(),
            "keys visible to each query, lower-right": (w_lower > 0).sum(-1).tolist(),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(causal_bias())
