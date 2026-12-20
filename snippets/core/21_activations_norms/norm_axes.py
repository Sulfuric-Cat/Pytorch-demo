"""Which values does each normalization layer pool together?

From torch-tour core/21, Activations, normalization, dropout and linear layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t21_activations_norms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def norm_axes(batch: int = 4, channels: int = 6, groups: int = 2, seed: int = 0) -> dict[str, Any]:
    """Find the statistics group of each layer by asking autograd.

    The input has shape (batch, channels, length). For one output element the
    gradient with respect to the input is non-zero exactly at the entries that
    were used to normalize it. Summed over `length`, that gives a batch x
    channels map of "who is in my group": a column for BatchNorm, a row for
    LayerNorm, a single cell for InstanceNorm, part of a row for GroupNorm.
    """
    g = torch.Generator().manual_seed(seed)
    length = 5
    layers: dict[str, nn.Module] = {
        "BatchNorm1d": nn.BatchNorm1d(channels),
        "LayerNorm": nn.LayerNorm([channels, length]),
        "InstanceNorm1d": nn.InstanceNorm1d(channels),
        f"GroupNorm({groups} groups)": nn.GroupNorm(groups, channels),
        "RMSNorm": nn.RMSNorm([channels, length]),
        "LocalResponseNorm(3)": nn.LocalResponseNorm(3),
    }
    sample, channel = 1, 2
    maps, rows = {}, []
    for name, layer in layers.items():
        x = torch.randn(batch, channels, length, generator=g) * 3 + 2
        x.requires_grad_()
        y = layer(x)
        (grad,) = torch.autograd.grad(y[sample, channel, 0], x)
        used = grad.abs() > 1e-9
        maps[name] = used.any(dim=2).float()
        y = y.detach()
        rows.append(
            {
                "layer": name,
                # LocalResponseNorm is the odd one: it looks at neighbouring
                # channels at the same position only, not along the length.
                "input entries one output depends on": int(used.sum()),
                # After normalization the pooled group has mean 0 and std 1;
                # which reduction shows that depends on the layer.
                "mean per channel (over batch, length)": float(y.mean(dim=(0, 2)).abs().max()),
                "mean per sample (over channels, length)": float(y.mean(dim=(1, 2)).abs().max()),
                "mean per sample and channel": float(y.mean(dim=2).abs().max()),
                "learnable parameters": sum(p.numel() for p in layer.parameters()),
                "buffers": sum(b.numel() for b in layer.buffers()),
            }
        )
    return {"maps": maps, "rows": rows, "probe": (sample, channel)}


if __name__ == "__main__":
    from pprint import pprint

    pprint(norm_axes())
