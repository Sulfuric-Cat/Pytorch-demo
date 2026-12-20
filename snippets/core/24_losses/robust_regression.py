"""Robust regression: fitting a line through outliers

From torch-tour core/24, Loss and distance functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t24_losses.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def _line_data(
    n: int, outliers: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """y = 2x + 1 with small noise, and a fraction of points pushed far up."""
    g = torch.Generator().manual_seed(seed)
    x = torch.linspace(-2, 2, n)
    y = 2 * x + 1 + 0.3 * torch.randn(n, generator=g)
    bad = torch.rand(n, generator=g) < outliers
    y = torch.where(bad, y + 12 + 3 * torch.rand(n, generator=g), y)
    return x, y, bad


@contextlib.contextmanager
def single_thread() -> Iterator[None]:
    """Run tiny optimizations on one intra-op thread, then restore the setting."""
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(saved)


def robust_regression(outliers: float = 0.15, delta: float = 1.0, seed: int = 0) -> dict[str, Any]:
    """Fit y = a x + b with four losses on data where some points are far off.

    MSE grows quadratically, so a few outliers dominate the total and drag
    the line towards them (it estimates the mean). L1 grows linearly and
    estimates the median, so it barely moves. Huber and SmoothL1 are quadratic
    near zero (smooth, well-behaved gradients) and linear beyond `delta`.
    HuberLoss(delta) equals delta x SmoothL1Loss(beta=delta), so the two have
    the same minimum and give the same line.
    """
    x, y, bad = _line_data(80, outliers, seed)
    losses = {
        "MSELoss": nn.MSELoss(),
        "L1Loss": nn.L1Loss(),
        f"HuberLoss(delta={delta:g})": nn.HuberLoss(delta=delta),
        f"SmoothL1Loss(beta={delta:g})": nn.SmoothL1Loss(beta=delta),
    }
    fits, params = {}, {}
    grid = torch.linspace(-2, 2, 50)
    # One (slope, intercept) row per loss, optimized together: the losses touch
    # disjoint rows, so summing them optimizes each line independently.
    w = torch.zeros(len(losses), 2, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=0.1)
    with single_thread():
        for _ in range(300):
            optimizer.zero_grad()
            total = sum(
                loss_fn(w[i, 0] * x + w[i, 1], y) for i, loss_fn in enumerate(losses.values())
            )
            total.backward()
            optimizer.step()
    for i, name in enumerate(losses):
        slope, intercept = (float(v) for v in w[i].detach())
        fits[name] = (slope * grid + intercept).tolist()
        params[name] = {"slope": round(slope, 3), "intercept": round(intercept, 3)}
    return {
        "x": x,
        "y": y,
        "outliers": bad.float(),
        "grid": grid.tolist(),
        "fits": fits,
        "parameters (true slope 2, intercept 1)": params,
        "number of outliers": int(bad.sum()),
        "HuberLoss(delta) == delta * SmoothL1Loss(beta=delta)": bool(
            torch.isclose(
                F.huber_loss(x, y, delta=delta), delta * F.smooth_l1_loss(x, y, beta=delta)
            )
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(robust_regression())
