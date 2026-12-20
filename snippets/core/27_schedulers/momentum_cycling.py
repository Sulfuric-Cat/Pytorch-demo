"""Momentum cycling in OneCycleLR and CyclicLR

From torch-tour core/27, LR schedulers and weight averaging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t27_schedulers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn
from torch.optim import lr_scheduler


def _optimizer(lr: float = 0.1, momentum: float = 0.9, groups: int = 1) -> torch.optim.SGD:
    """A throwaway optimizer: a scheduler only needs something whose lr it can set."""
    params = [{"params": [nn.Parameter(torch.zeros(1))]} for _ in range(groups)]
    return torch.optim.SGD(params, lr=lr, momentum=momentum)


def _trace(
    optimizer: torch.optim.Optimizer,
    scheduler: lr_scheduler.LRScheduler,
    steps: int,
    metric: Callable[[int], float] | None = None,
    key: str = "lr",
) -> list[float]:
    """The value of `key` in the first parameter group during each of `steps` steps."""
    values = []
    for step in range(steps):
        values.append(optimizer.param_groups[0][key])
        # The order that the docs require: the optimizer first, then the scheduler.
        optimizer.step()
        if metric is None:
            scheduler.step()
        else:
            scheduler.step(metric(step))
    return values


def momentum_cycling(
    steps: int = 100, max_lr: float = 0.1, pct_start: float = 0.3, three_phase: bool = False
) -> dict[str, dict[str, list[float]]]:
    """These two schedulers move the momentum too, opposite to the learning rate.

    A high learning rate and a high momentum both enlarge the effective step;
    lowering one while raising the other keeps training stable at the peak. With
    Adam-style optimizers the cycled value is beta1.
    """
    s = lr_scheduler
    out: dict[str, dict[str, list[float]]] = {}

    optimizer = _optimizer(lr=max_lr)
    one_cycle = s.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        total_steps=steps,
        pct_start=pct_start,
        three_phase=three_phase,
        # The cycle starts at max_lr / div_factor and ends far below that.
        div_factor=25.0,
        final_div_factor=1e4,
        base_momentum=0.85,
        max_momentum=0.95,
    )
    lr, momentum = [], []
    for _ in range(steps):
        lr.append(optimizer.param_groups[0]["lr"])
        momentum.append(optimizer.param_groups[0]["momentum"])
        optimizer.step()
        # OneCycleLR knows its length: one step() more than total_steps raises.
        if len(lr) < steps:
            one_cycle.step()
    out["OneCycleLR (SGD)"] = {"lr": lr, "momentum": momentum}

    optimizer = _optimizer(lr=max_lr)
    cyclic = s.CyclicLR(
        optimizer,
        base_lr=max_lr / 10,
        max_lr=max_lr,
        step_size_up=steps // 8,
        mode="triangular",
        cycle_momentum=True,
        base_momentum=0.8,
        max_momentum=0.9,
    )
    out["CyclicLR (SGD)"] = {
        "lr": _trace(optimizer, cyclic, steps),
    }
    optimizer = _optimizer(lr=max_lr)
    cyclic = s.CyclicLR(optimizer, max_lr / 10, max_lr, step_size_up=steps // 8)
    out["CyclicLR (SGD)"]["momentum"] = _trace(optimizer, cyclic, steps, key="momentum")

    adam = torch.optim.Adam([nn.Parameter(torch.zeros(1))], lr=max_lr)
    one_cycle = s.OneCycleLR(adam, max_lr=max_lr, total_steps=steps, pct_start=pct_start)
    lr, beta1 = [], []
    for _ in range(steps):
        lr.append(adam.param_groups[0]["lr"])
        beta1.append(adam.param_groups[0]["betas"][0])
        adam.step()
        if len(lr) < steps:
            one_cycle.step()
    out["OneCycleLR (Adam: beta1 is cycled)"] = {"lr": lr, "momentum": beta1}
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(momentum_cycling())
