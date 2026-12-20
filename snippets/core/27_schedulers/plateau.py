"""ReduceLROnPlateau: a schedule driven by a metric

From torch-tour core/27, LR schedulers and weight averaging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t27_schedulers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.optim import lr_scheduler


def _optimizer(lr: float = 0.1, momentum: float = 0.9, groups: int = 1) -> torch.optim.SGD:
    """A throwaway optimizer: a scheduler only needs something whose lr it can set."""
    params = [{"params": [nn.Parameter(torch.zeros(1))]} for _ in range(groups)]
    return torch.optim.SGD(params, lr=lr, momentum=momentum)


def plateau(
    steps: int = 80,
    patience: int = 5,
    factor: float = 0.5,
    cooldown: int = 0,
    threshold: float = 1e-4,
    noise: float = 0.01,
) -> dict[str, Any]:
    """Cut the learning rate when the validation loss stops improving.

    The scheduler counts "bad" steps: steps whose metric is not better than the
    best so far by more than `threshold`. After more than `patience` of them in
    a row it multiplies the lr by `factor`, then ignores the metric for
    `cooldown` steps. The loss here is synthetic: it falls for a while after
    every cut and then stalls, like a real one.
    """
    optimizer = _optimizer(lr=0.1)
    scheduler = lr_scheduler.ReduceLROnPlateau(
        optimizer,
        # "min" for a loss, "max" for an accuracy.
        mode="min",
        factor=factor,
        patience=patience,
        threshold=threshold,
        cooldown=cooldown,
        min_lr=1e-4,
    )
    g = torch.Generator().manual_seed(0)
    lrs, losses, cuts = [], [], []
    level, floor = 1.0, 0.5
    for step in range(steps):
        lr = optimizer.param_groups[0]["lr"]
        # Each lr has a floor it can reach; a smaller lr reaches a lower floor.
        floor = 0.2 + 3.0 * lr
        level = floor + (level - floor) * 0.8
        loss = level + noise * float(torch.randn((), generator=g))
        lrs.append(lr)
        losses.append(loss)
        optimizer.step()
        # Unlike the other schedulers, step() takes the metric.
        scheduler.step(loss)
        if optimizer.param_groups[0]["lr"] < lr:
            cuts.append(step + 1)
    return {
        "lr": lrs,
        "validation loss": losses,
        "cuts at steps": cuts,
        "final lr": scheduler.get_last_lr()[0],
        "best metric seen": scheduler.best,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(plateau())
