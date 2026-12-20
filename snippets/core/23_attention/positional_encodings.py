"""Positional encodings: why attention needs them, and three ways to add them

From torch-tour core/23, Attention and transformers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t23_attention.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def sinusoidal_table(length: int, d_model: int) -> torch.Tensor:
    """The fixed encoding of "Attention Is All You Need": sines and cosines of geometric
    frequencies, interleaved along the feature axis."""
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    freq = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * -(math.log(1e4) / d_model))
    table = torch.zeros(length, d_model)
    table[:, 0::2] = torch.sin(position * freq)
    table[:, 1::2] = torch.cos(position * freq)
    return table


def rotary(x: torch.Tensor, positions: torch.Tensor, base: float = 1e4) -> torch.Tensor:
    """Rotary position embedding (RoPE): rotate each feature pair by position x frequency."""
    d = x.shape[-1]
    freq = base ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)
    angle = positions.float().unsqueeze(-1) * freq
    cos, sin = angle.cos(), angle.sin()
    even, odd = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = even * cos - odd * sin
    out[..., 1::2] = even * sin + odd * cos
    return out


def positional_encodings(length: int = 32, d_model: int = 32, seed: int = 0) -> dict[str, Any]:
    """Attention treats its input as a set; positional information has to be added.

    Without it, permuting the tokens just permutes the output (the layer is
    permutation-equivariant), so "reverse the sequence" cannot even be
    expressed. Sinusoidal tables and learned embeddings add a position vector
    to each token; RoPE rotates queries and keys instead, so that their dot
    product depends only on the distance between positions.
    """
    torch.manual_seed(seed)
    table = sinusoidal_table(length, d_model)
    unit = F.normalize(table, dim=1)
    layer = nn.TransformerEncoderLayer(d_model, 4, 64, dropout=0.0, batch_first=True).eval()
    x = torch.randn(1, 8, d_model)
    perm = torch.randperm(8)
    learned = nn.Embedding(length, d_model)
    with torch.no_grad():
        plain_equivariant = torch.allclose(layer(x[:, perm]), layer(x)[:, perm], atol=1e-5)
        pe = table[:8]
        with_pe = torch.allclose(layer(x[:, perm] + pe), (layer(x + pe))[:, perm], atol=1e-5)

    q, k = torch.randn(d_model), torch.randn(d_model)

    def score(m: int, n: int) -> float:
        return float(rotary(q, torch.tensor(m)) @ rotary(k, torch.tensor(n)))

    return {
        "table": table,
        "similarity": unit @ unit.T,
        "facts": {
            "encoder layer without positions: permuting input permutes output": plain_equivariant,
            "... still true once sinusoidal positions are added": with_pe,
            "learned table (nn.Embedding) shape": tuple(learned.weight.shape),
            # The same offset gives the same score wherever it sits: RoPE scores
            # depend on m - n only.
            "RoPE score(q at 3, k at 1)": round(score(3, 1), 5),
            "RoPE score(q at 13, k at 11)": round(score(13, 11), 5),
            "RoPE score(q at 3, k at 2)": round(score(3, 2), 5),
            "RoPE keeps vector norms": bool(
                torch.isclose(rotary(q, torch.tensor(7)).norm(), q.norm(), atol=1e-5)
            ),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(positional_encodings())
