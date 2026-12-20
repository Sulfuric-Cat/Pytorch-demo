"""Linear layers: Identity, Linear, Bilinear, LazyLinear

From torch-tour core/21, Activations, normalization, dropout and linear layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t21_activations_norms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def linear_layers(in_features: int = 4, out_features: int = 3, seed: int = 0) -> dict[str, Any]:
    """The affine building blocks and what shapes they accept."""
    torch.manual_seed(seed)
    linear = nn.Linear(in_features, out_features)
    x = torch.randn(2, 5, in_features)
    y = linear(x)
    bilinear = nn.Bilinear(in_features, 6, out_features)
    a, b = torch.randn(2, in_features), torch.randn(2, 6)
    lazy = nn.LazyLinear(out_features)
    lazy(x)
    return {
        # The weight is stored as (out, in): y = x @ W.T + b.
        "Linear weight shape (out, in)": tuple(linear.weight.shape),
        "Linear == x @ W.T + b": bool(torch.allclose(y, x @ linear.weight.T + linear.bias)),
        # Only the last dimension is transformed; all leading ones are batch.
        "Linear on (2, 5, in) gives": tuple(y.shape),
        "F.linear == Linear": bool(torch.equal(F.linear(x, linear.weight, linear.bias), y)),
        "Linear(bias=False) parameters": sum(
            p.numel() for p in nn.Linear(in_features, out_features, bias=False).parameters()
        ),
        # Bilinear: one matrix per output, y_k = a^T W_k b + bias_k. It models
        # interactions between two inputs.
        "Bilinear weight shape (out, in1, in2)": tuple(bilinear.weight.shape),
        "Bilinear == einsum('bi,kij,bj->bk') + bias": bool(
            torch.allclose(
                bilinear(a, b),
                torch.einsum("bi,kij,bj->bk", a, bilinear.weight, b) + bilinear.bias,
                atol=1e-5,
            )
        ),
        "F.bilinear == Bilinear": bool(
            torch.equal(F.bilinear(a, b, bilinear.weight, bilinear.bias), bilinear(a, b))
        ),
        "LazyLinear inferred weight shape": tuple(lazy.weight.shape),
        # Identity ignores its constructor arguments and returns its input: a
        # placeholder for "remove this layer" (model.fc = nn.Identity()).
        "Identity returns the same tensor object": nn.Identity(54, unused="ok")(x) is x,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(linear_layers())
