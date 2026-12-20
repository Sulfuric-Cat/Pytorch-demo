"""The order rule: optimizer.step() before scheduler.step()

From torch-tour core/27, LR schedulers and weight averaging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t27_schedulers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
from torch import nn
from torch.optim import lr_scheduler


def _optimizer(lr: float = 0.1, momentum: float = 0.9, groups: int = 1) -> torch.optim.SGD:
    """A throwaway optimizer: a scheduler only needs something whose lr it can set."""
    params = [{"params": [nn.Parameter(torch.zeros(1))]} for _ in range(groups)]
    return torch.optim.SGD(params, lr=lr, momentum=momentum)


def step_order() -> dict[str, Any]:
    """What goes wrong when the scheduler is stepped first, and how to read the current lr."""
    out: dict[str, Any] = {}

    def run(scheduler_first: bool) -> tuple[list[float], list[str]]:
        optimizer = _optimizer(lr=1.0)
        scheduler = lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        used = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(4):
                if scheduler_first:
                    scheduler.step()
                # The lr that this optimizer step really uses.
                used.append(optimizer.param_groups[0]["lr"])
                optimizer.step()
                if not scheduler_first:
                    scheduler.step()
        return used, [str(w.message).split(". ")[0] for w in caught]

    out["lr used, optimizer first"], _ = run(scheduler_first=False)
    # Stepping the scheduler first skips the first value of the schedule: no
    # update is ever made with the initial lr. PyTorch notices and warns.
    out["lr used, scheduler first"], messages = run(scheduler_first=True)
    out["warning"] = messages[0] if messages else "none"

    optimizer = _optimizer(lr=1.0, groups=2)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
    optimizer.step()
    scheduler.step()
    # get_last_lr() returns what the scheduler last wrote: one value per
    # parameter group. It is the same number as param_group["lr"].
    out["get_last_lr()"] = scheduler.get_last_lr()
    # Every scheduler, ReduceLROnPlateau included, derives from one base class.
    out["isinstance(scheduler, LRScheduler)"] = isinstance(scheduler, lr_scheduler.LRScheduler)
    out["param_groups lr"] = [group["lr"] for group in optimizer.param_groups]
    # The scheduler's step counter; it started at 0 when the scheduler was built.
    out["last_epoch after one step"] = scheduler.last_epoch
    # The initial lr is remembered in the group, so the schedule can be recomputed.
    out["initial_lr stored in the group"] = optimizer.param_groups[0]["initial_lr"]

    # Per batch or per epoch? It only has to match how the scheduler was sized.
    batches_per_epoch, epochs = 5, 4
    per_epoch = _optimizer(lr=1.0)
    epoch_scheduler = lr_scheduler.CosineAnnealingLR(per_epoch, T_max=epochs)
    per_batch = _optimizer(lr=1.0)
    batch_scheduler = lr_scheduler.CosineAnnealingLR(per_batch, T_max=epochs * batches_per_epoch)
    stairs, smooth = [], []
    for _ in range(epochs):
        for _ in range(batches_per_epoch):
            stairs.append(per_epoch.param_groups[0]["lr"])
            smooth.append(per_batch.param_groups[0]["lr"])
            per_epoch.step()
            per_batch.step()
            batch_scheduler.step()
        epoch_scheduler.step()
    out["stepped once per epoch"] = stairs
    out["stepped once per batch"] = smooth
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(step_order())
