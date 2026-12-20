"""Scheduler state_dict and resuming

From torch-tour core/27, LR schedulers and weight averaging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t27_schedulers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path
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


def state_and_resume(total: int = 20, stop_at: int = 7) -> dict[str, Any]:
    """Save optimizer and scheduler mid-run, rebuild both from scratch, and continue.

    A scheduler's state is small (its step counter and last values), but it is
    only half of the picture: the current lr lives in the optimizer. Both state
    dicts must be restored, and the optimizer's first.
    """

    def build() -> tuple[torch.optim.Optimizer, Any]:
        optimizer = _optimizer(lr=1.0)
        return optimizer, lr_scheduler.CosineAnnealingLR(optimizer, T_max=total)

    def advance(optimizer: torch.optim.Optimizer, scheduler: Any, steps: int) -> list[float]:
        return _trace(optimizer, scheduler, steps)

    optimizer, scheduler = build()
    uninterrupted = advance(optimizer, scheduler, total)

    optimizer, scheduler = build()
    first_part = advance(optimizer, scheduler, stop_at)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "checkpoint.pt"
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, path)
        checkpoint = torch.load(path)

    optimizer, scheduler = build()
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    resumed = first_part + advance(optimizer, scheduler, total - stop_at)

    # The common mistake: restore the optimizer, then build a new scheduler and
    # forget its state. The new scheduler believes it is at step 0 while the
    # optimizer's lr is already part-way down, and the curve is no longer the
    # one that was planned.
    optimizer, _ = build()
    optimizer.load_state_dict(checkpoint["optimizer"])
    fresh_scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=total)
    forgot = first_part + advance(optimizer, fresh_scheduler, total - stop_at)

    return {
        "curves": {
            "uninterrupted": uninterrupted,
            "resumed with both state dicts": resumed,
            "scheduler state forgotten": forgot,
        },
        "resumed equals uninterrupted": resumed == uninterrupted,
        "forgotten state equals uninterrupted": forgot == uninterrupted,
        "scheduler state_dict": {
            k: v for k, v in checkpoint["scheduler"].items() if not k.startswith("_")
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(state_and_resume())
