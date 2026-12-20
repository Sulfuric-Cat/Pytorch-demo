"""All fifteen schedulers as curves

From torch-tour core/27, LR schedulers and weight averaging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t27_schedulers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.optim import lr_scheduler

_SCHEDULERS = (
    "LambdaLR",
    "MultiplicativeLR",
    "StepLR",
    "MultiStepLR",
    "ConstantLR",
    "LinearLR",
    "ExponentialLR",
    "PolynomialLR",
    "CosineAnnealingLR",
    "ChainedScheduler",
    "SequentialLR",
    "ReduceLROnPlateau",
    "CyclicLR",
    "OneCycleLR",
    "CosineAnnealingWarmRestarts",
)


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


def scheduler_gallery(
    steps: int = 100,
    base_lr: float = 0.1,
    step_size: int = 25,
    gamma: float = 0.5,
    warmup: int = 10,
    cycle: int = 30,
    eta_min: float = 0.001,
    power: float = 2.0,
) -> dict[str, list[float]]:
    """Run every scheduler for `steps` steps and record the learning rate.

    A scheduler does nothing but rewrite `param_group["lr"]` each time `step()`
    is called. "Epoch" in the argument names is historical: the unit is whatever
    interval you call `step()` at, and here that is one optimizer step.
    """
    s = lr_scheduler
    # Each entry builds a fresh optimizer, because a scheduler edits the
    # optimizer it is attached to and two of them would fight over the same lr.
    builders: dict[str, Callable[[torch.optim.Optimizer], Any]] = {
        # lr = base_lr * f(step): any shape you can write as a function.
        "LambdaLR": lambda o: s.LambdaLR(o, lambda step: 1 / (1 + 0.05 * step)),
        # lr = previous lr * f(step): the factors accumulate.
        "MultiplicativeLR": lambda o: s.MultiplicativeLR(o, lambda step: 0.97),
        "StepLR": lambda o: s.StepLR(o, step_size=step_size, gamma=gamma),
        "MultiStepLR": lambda o: s.MultiStepLR(
            o, milestones=[steps // 2, steps * 3 // 4], gamma=gamma
        ),
        # A lower lr for the first `warmup` steps, then the full one.
        "ConstantLR": lambda o: s.ConstantLR(o, factor=0.25, total_iters=warmup),
        "LinearLR": lambda o: s.LinearLR(o, start_factor=0.1, end_factor=1.0, total_iters=warmup),
        "ExponentialLR": lambda o: s.ExponentialLR(o, gamma=gamma ** (1 / step_size)),
        "PolynomialLR": lambda o: s.PolynomialLR(o, total_iters=steps, power=power),
        "CosineAnnealingLR": lambda o: s.CosineAnnealingLR(o, T_max=steps, eta_min=eta_min),
        # Both members are applied at every step, so their factors multiply.
        "ChainedScheduler": lambda o: s.ChainedScheduler(
            [
                s.LinearLR(o, start_factor=0.1, total_iters=warmup),
                s.ExponentialLR(o, gamma=gamma ** (1 / step_size)),
            ],
            optimizer=o,
        ),
        # One member at a time: the first until the milestone, then the second.
        "SequentialLR": lambda o: s.SequentialLR(
            o,
            [
                s.LinearLR(o, start_factor=0.1, total_iters=warmup),
                s.CosineAnnealingLR(o, T_max=max(steps - warmup, 1), eta_min=eta_min),
            ],
            milestones=[warmup],
        ),
        "CyclicLR": lambda o: s.CyclicLR(
            o, base_lr=base_lr / 10, max_lr=base_lr, step_size_up=cycle // 2, mode="triangular2"
        ),
        "OneCycleLR": lambda o: s.OneCycleLR(o, max_lr=base_lr, total_steps=steps),
        "CosineAnnealingWarmRestarts": lambda o: s.CosineAnnealingWarmRestarts(
            o, T_0=cycle, T_mult=2, eta_min=eta_min
        ),
    }
    curves = {}
    for name, build in builders.items():
        optimizer = _optimizer(base_lr)
        curves[name] = _trace(optimizer, build(optimizer), steps)

    # ReduceLROnPlateau is the odd one out: it reacts to a number you pass in.
    # Here the "validation loss" improves for the first third and then stalls.
    optimizer = _optimizer(base_lr)
    plateau = s.ReduceLROnPlateau(optimizer, mode="min", factor=gamma, patience=5, min_lr=eta_min)
    curves["ReduceLROnPlateau"] = _trace(
        optimizer, plateau, steps, metric=lambda step: max(1.0 - step / (steps / 3), 0.2)
    )
    return {name: curves[name] for name in _SCHEDULERS}


if __name__ == "__main__":
    from pprint import pprint

    pprint(scheduler_gallery())
