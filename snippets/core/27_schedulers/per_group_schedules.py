"""Per-group schedules

From torch-tour core/27, LR schedulers and weight averaging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t27_schedulers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.optim import lr_scheduler


def per_group_schedules(steps: int = 60) -> dict[str, dict[str, list[float]]]:
    """Give each parameter group its own curve.

    Every scheduler scales each group's own initial lr, so groups with different
    learning rates already get different curves. Arguments that accept a list
    (one entry per group) go further: a different function, peak or floor.
    """
    s = lr_scheduler

    def trace(optimizer: torch.optim.Optimizer, scheduler: Any) -> dict[str, list[float]]:
        groups: dict[str, list[float]] = {"backbone": [], "head": []}
        for _ in range(steps):
            for name, group in zip(groups, optimizer.param_groups, strict=True):
                groups[name].append(group["lr"])
            optimizer.step()
            scheduler.step()
        return groups

    def two_groups() -> torch.optim.SGD:
        return torch.optim.SGD(
            [
                {"params": [nn.Parameter(torch.zeros(1))], "lr": 0.01},
                {"params": [nn.Parameter(torch.zeros(1))], "lr": 0.1},
            ],
            momentum=0.9,
        )

    out = {}
    optimizer = two_groups()
    # One schedule, two initial learning rates: the curves differ by a constant factor.
    out["CosineAnnealingLR (one schedule, two base lrs)"] = trace(
        optimizer, s.CosineAnnealingLR(optimizer, T_max=steps)
    )
    optimizer = two_groups()
    # A list of functions: the backbone stays frozen for the first third.
    out["LambdaLR (a function per group)"] = trace(
        optimizer,
        s.LambdaLR(optimizer, [lambda step: 0.0 if step < steps // 3 else 1.0, lambda step: 1.0]),
    )
    optimizer = two_groups()
    out["OneCycleLR (a max_lr per group)"] = trace(
        optimizer, s.OneCycleLR(optimizer, max_lr=[0.02, 0.3], total_steps=steps + 1)
    )
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(per_group_schedules())
