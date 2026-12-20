"""orthogonal, spectral_norm and weight_norm parametrizations

From torch-tour core/25, Initialization, parametrization and pruning. Runs on its own; needs torch.

Generated from src/torch_tour/core/t25_init_parametrize.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrizations


def builtin_parametrizations(kind: str = "orthogonal", steps: int = 30) -> dict[str, Any]:
    """Train a small layer for a few steps and check the constraint after each.

    `orthogonal` keeps W^T W = I (so the layer preserves norms). `spectral_norm`
    divides W by an estimate of its largest singular value, obtained by power
    iteration that advances one step each time the weight is computed in
    training mode, so the result is close to (not exactly) 1.
    `weight_norm` splits W into a magnitude g and a direction v. These are the
    parametrization-based replacements of the old hook-based
    `torch.nn.utils.weight_norm` / `spectral_norm`.
    """
    torch.manual_seed(0)
    layer = nn.Linear(6, 6)
    if kind == "orthogonal":
        parametrizations.orthogonal(layer)
    elif kind == "spectral_norm":
        parametrizations.spectral_norm(layer)
    else:
        parametrizations.weight_norm(layer)
    optimizer = torch.optim.Adam(layer.parameters(), lr=0.05)
    x, y = torch.randn(64, 6), 3 * torch.randn(64, 6)
    largest, losses = [], []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = F.mse_loss(layer(x), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        largest.append(float(torch.linalg.matrix_norm(layer.weight.detach(), ord=2)))
    w = layer.weight.detach()
    facts: dict[str, Any] = {
        "parameters": {n: tuple(p.shape) for n, p in layer.named_parameters()},
        "buffers": [n for n, _ in layer.named_buffers()],
        "singular values of the weight": [round(float(s), 3) for s in torch.linalg.svdvals(w)],
    }
    if kind == "orthogonal":
        facts["W^T W == I"] = bool(torch.allclose(w.T @ w, torch.eye(6), atol=1e-4))
    elif kind == "spectral_norm":
        # The power-iteration estimate lags behind the latest optimizer step, so the
        # norm is close to 1 rather than exactly 1. Eval mode stops the iteration.
        layer.eval()
        facts["largest singular value (eval mode)"] = round(
            float(torch.linalg.matrix_norm(layer.weight.detach(), ord=2)), 4
        )
    else:
        g = layer.parametrizations.weight.original0.detach()
        v = layer.parametrizations.weight.original1.detach()
        # weight = g * v / ||v||, with the norm taken per output row (dim=0 default).
        facts["weight == g * v / ||v|| (per row)"] = bool(
            torch.allclose(w, g * v / v.norm(dim=1, keepdim=True), atol=1e-6)
        )
        facts["g == row norms of the weight"] = bool(
            torch.allclose(g.flatten(), w.norm(dim=1), atol=1e-6)
        )
    return {"largest singular value per step": largest, "loss": losses, "facts": facts}


if __name__ == "__main__":
    from pprint import pprint

    pprint(builtin_parametrizations())
