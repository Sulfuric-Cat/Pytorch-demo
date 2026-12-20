"""Warmup plus cosine: SequentialLR versus ChainedScheduler

From torch-tour core/27, LR schedulers and weight averaging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t27_schedulers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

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


def warmup_cosine(
    steps: int = 100, warmup: int = 10, base_lr: float = 0.1, eta_min: float = 0.0
) -> dict[str, Any]:
    """Three ways to build the most common schedule, and how they differ.

    SequentialLR switches from one scheduler to the next at a milestone.
    ChainedScheduler applies all of its schedulers at every step, so the cosine
    is already decaying during the warmup. LambdaLR with the formula written
    out is the reference.
    """
    s = lr_scheduler

    def sequential(o: torch.optim.Optimizer) -> Any:
        return s.SequentialLR(
            o,
            [
                s.LinearLR(o, start_factor=1 / warmup, end_factor=1.0, total_iters=warmup),
                # The cosine gets the steps that remain after the warmup.
                s.CosineAnnealingLR(o, T_max=steps - warmup, eta_min=eta_min),
            ],
            milestones=[warmup],
        )

    def chained(o: torch.optim.Optimizer) -> Any:
        return s.ChainedScheduler(
            [
                s.LinearLR(o, start_factor=1 / warmup, end_factor=1.0, total_iters=warmup),
                s.CosineAnnealingLR(o, T_max=steps, eta_min=eta_min),
            ],
            optimizer=o,
        )

    def closed_form(step: int) -> float:
        if step < warmup:
            # LinearLR's ramp: from 1 / warmup at step 0 to 1 at step `warmup`.
            return 1 / warmup + (1 - 1 / warmup) * step / warmup
        progress = (step - warmup) / max(steps - warmup, 1)
        floor = eta_min / base_lr
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

    curves = {}
    for name, build in (
        ("SequentialLR(LinearLR -> CosineAnnealingLR)", sequential),
        ("ChainedScheduler([LinearLR, CosineAnnealingLR])", chained),
        ("LambdaLR(closed form)", lambda o: s.LambdaLR(o, closed_form)),
    ):
        optimizer = _optimizer(base_lr)
        curves[name] = _trace(optimizer, build(optimizer), steps)
    names = list(curves)
    return {
        "curves": curves,
        "peak lr": {name: max(values) for name, values in curves.items()},
        "max |SequentialLR - closed form|": max(
            abs(a - b) for a, b in zip(curves[names[0]], curves[names[2]], strict=True)
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(warmup_cosine())
