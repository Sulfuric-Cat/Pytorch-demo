"""core/27 · LR schedulers and weight averaging.

The learning rate is the hyperparameter that matters most, and almost no
serious training run keeps it constant. This topic draws every scheduler in
torch.optim.lr_scheduler as a curve, shows the rules for stepping, saving and
resuming them, and then covers the other cheap trick for better final weights:
averaging them with SWA or EMA.

Docs: https://docs.pytorch.org/docs/2.15/optim.html#how-to-adjust-learning-rate
      https://docs.pytorch.org/docs/2.15/optim.html#weight-averaging-swa-and-ema
"""

from __future__ import annotations

import contextlib
import copy
import functools
import math
import tempfile
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import lr_scheduler, swa_utils
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from torch_tour import data
from torch_tour.registry import Api, Topic, demo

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

TOPIC = Topic(
    id="core/27",
    title="LR schedulers and weight averaging",
    summary=(
        "All fifteen learning-rate schedulers as curves, warmup plus cosine built two ways, "
        "the step-order rule, saving and resuming, loading optimizer state by parameter "
        "name, and SWA / EMA weight averaging compared with the raw model on a noisy run."
    ),
    apis=(
        Api("torch.optim.lr_scheduler.LRScheduler"),
        *(Api(f"torch.optim.lr_scheduler.{name}") for name in _SCHEDULERS),
        Api("torch.optim.lr_scheduler.LRScheduler.get_last_lr"),
        Api("torch.optim.Optimizer.register_load_state_dict_pre_hook"),
        Api("torch.optim.swa_utils.AveragedModel"),
        Api("torch.optim.swa_utils.AveragedModel.update_parameters"),
        Api("torch.optim.swa_utils.SWALR"),
        Api("torch.optim.swa_utils.update_bn"),
        Api("torch.optim.swa_utils.get_ema_multi_avg_fn"),
        Api("torch.optim.swa_utils.get_ema_avg_fn"),
        Api("torch.optim.swa_utils.get_swa_multi_avg_fn"),
        Api("torch.optim.swa_utils.get_swa_avg_fn"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/optim.html#how-to-adjust-learning-rate",
        "https://docs.pytorch.org/docs/2.15/optim.html"
        "#how-to-utilize-named-parameters-to-load-optimizer-state-dict",
        "https://docs.pytorch.org/docs/2.15/optim.html#weight-averaging-swa-and-ema",
    ),
)


@contextlib.contextmanager
def _one_thread() -> Iterator[None]:
    """Run the enclosed tiny-model code on a single thread.

    For tensors this small the arithmetic costs less than handing work to the
    thread pool, and when other processes compete for the cores those hand-offs
    can stall: the same loop was measured at 0.1 s on one thread and over 10 s
    on four on a busy machine. The thread count is process-wide state, so it is
    always put back.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _one_thread_per_step(fn: Callable[..., Iterator[Any]]) -> Callable[..., Iterator[Any]]:
    """Make a training generator compute each step inside `_one_thread`.

    The count is restored before every `yield`, so the code that consumes the
    records (plotting, other notebook cells) never sees the changed setting,
    even if it stops iterating half-way.
    """

    @functools.wraps(fn)
    def stepwise(*args: Any, **kwargs: Any) -> Iterator[Any]:
        steps = fn(*args, **kwargs)
        while True:
            with _one_thread():
                record = next(steps, None)
            if record is None:
                return
            yield record

    return stepwise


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


@demo("All fifteen schedulers as curves")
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


@demo("Warmup plus cosine: SequentialLR versus ChainedScheduler")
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


@demo("ReduceLROnPlateau: a schedule driven by a metric")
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


@demo("Momentum cycling in OneCycleLR and CyclicLR")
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


@demo("The order rule: optimizer.step() before scheduler.step()")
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


@demo("Scheduler state_dict and resuming")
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


@demo("Per-group schedules")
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


class _OneLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class _TwoLayers(nn.Module):
    """The same layer twice, as when one expert is split into two."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(3, 4)
        self.fc2 = nn.Linear(3, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.fc1(x) + self.fc2(x)) / 2


@demo("Loading optimizer state by parameter name")
def named_parameter_state() -> dict[str, Any]:
    """Use parameter names to load optimizer state into a model that changed.

    An optimizer built from `named_parameters()` writes the names into its
    state_dict. `load_state_dict` still matches by position, so the names only
    help through a `register_load_state_dict_pre_hook` that rewrites the saved
    state. Two cases from the docs: the same parameters in another order, and
    one layer duplicated into two.
    """
    torch.manual_seed(0)
    model = _OneLayer()
    optimizer = torch.optim.SGD(model.named_parameters(), lr=0.01, momentum=0.9)
    model(torch.randn(8, 3)).square().mean().backward()
    optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    weight_buffer = saved["state"][0]["momentum_buffer"]
    out: dict[str, Any] = {
        "param_names in the saved state": saved["param_groups"][0]["param_names"]
    }

    def by_name(lookup: dict[str, str]) -> Callable[[torch.optim.Optimizer, dict], dict]:
        """A hook that fills each parameter's state from the saved entry named by `lookup`."""

        def adapt(target: torch.optim.Optimizer, loaded: dict) -> dict:
            adapted = copy.deepcopy(target.state_dict())
            saved_group, new_group = loaded["param_groups"][0], adapted["param_groups"][0]
            # Hyperparameters travel with the checkpoint too.
            for key, value in saved_group.items():
                if key not in ("params", "param_names"):
                    new_group[key] = value
            for param_id, name in zip(new_group["params"], new_group["param_names"], strict=True):
                position = saved_group["param_names"].index(lookup[name])
                saved_id = saved_group["params"][position]
                if saved_id in loaded["state"]:
                    adapted["state"][param_id] = copy.deepcopy(loaded["state"][saved_id])
            return adapted

        return adapt

    # --- Case 1: same parameters, passed in the opposite order ---
    reordered = list(model.named_parameters())[::-1]  # bias first, then weight
    positional = torch.optim.SGD(reordered, lr=0.01, momentum=0.9)
    positional.load_state_dict(copy.deepcopy(saved))
    # Without a hook, position 0 of the saved state lands on the bias.
    out["no hook: shape of the buffer given to the bias"] = tuple(
        positional.state[model.fc.bias]["momentum_buffer"].shape
    )
    named = torch.optim.SGD(reordered, lr=0.01, momentum=0.9)
    named.register_load_state_dict_pre_hook(
        by_name({"fc.weight": "fc.weight", "fc.bias": "fc.bias"})
    )
    named.load_state_dict(copy.deepcopy(saved))
    out["with hook: shape of the buffer given to the bias"] = tuple(
        named.state[model.fc.bias]["momentum_buffer"].shape
    )

    # --- Case 2: one layer became two; both start from the old layer's state ---
    wider = _TwoLayers()
    optimizer2 = torch.optim.SGD(wider.named_parameters(), lr=0.5, momentum=0.9)
    optimizer2.register_load_state_dict_pre_hook(
        by_name(
            {
                "fc1.weight": "fc.weight",
                "fc1.bias": "fc.bias",
                "fc2.weight": "fc.weight",
                "fc2.bias": "fc.bias",
            }
        )
    )
    optimizer2.load_state_dict(copy.deepcopy(saved))
    out["fc1 and fc2 both got fc's momentum buffer"] = bool(
        torch.equal(optimizer2.state[wider.fc1.weight]["momentum_buffer"], weight_buffer)
        and torch.equal(optimizer2.state[wider.fc2.weight]["momentum_buffer"], weight_buffer)
    )
    # Copies, not one shared tensor: the two layers will diverge from here on.
    out["the two buffers are separate tensors"] = (
        optimizer2.state[wider.fc1.weight]["momentum_buffer"]
        is not optimizer2.state[wider.fc2.weight]["momentum_buffer"]
    )
    out["lr after loading (the saved 0.01 replaced 0.5)"] = optimizer2.param_groups[0]["lr"]
    return out


@demo("AveragedModel: SWA and EMA on numbers you can check")
def averaging_functions(decay: float = 0.9) -> dict[str, Any]:
    """Feed a 'model' with one weight the values 1, 2, 3, 4 and watch each average.

    SWA is the plain running mean of the weights it was shown; EMA forgets old
    weights exponentially. `avg_fn` computes one parameter at a time,
    `multi_avg_fn` updates all parameters in place in one call (faster for
    large models). The four `get_*` helpers return ready-made functions of both
    kinds.
    """
    model = nn.Linear(1, 1, bias=False)
    u = swa_utils
    averages = {
        "SWA (default)": u.AveragedModel(model),
        "SWA, get_swa_avg_fn()": u.AveragedModel(model, avg_fn=u.get_swa_avg_fn()),
        "SWA, get_swa_multi_avg_fn()": u.AveragedModel(
            model, multi_avg_fn=u.get_swa_multi_avg_fn()
        ),
        "EMA, get_ema_avg_fn(decay)": u.AveragedModel(model, avg_fn=u.get_ema_avg_fn(decay)),
        "EMA, get_ema_multi_avg_fn(decay)": u.AveragedModel(
            model, multi_avg_fn=u.get_ema_multi_avg_fn(decay)
        ),
        # Any rule you like: (current average, new weights, number averaged so far).
        "custom avg_fn: maximum so far": u.AveragedModel(
            model, avg_fn=lambda average, new, count: torch.maximum(average, new)
        ),
    }
    values = [1.0, 2.0, 3.0, 4.0]
    history: dict[str, list[float]] = {name: [] for name in averages}
    for value in values:
        with torch.no_grad():
            model.weight.fill_(value)
        for name, average in averages.items():
            # The first call copies the weights; later calls apply the rule.
            average.update_parameters(model)
            history[name].append(float(average.module.weight.detach()))

    ema_expected, ema = [], 0.0
    for i, value in enumerate(values):
        ema = value if i == 0 else decay * ema + (1 - decay) * value
        ema_expected.append(ema)
    swa = averages["SWA (default)"]
    return {
        "weights shown": values,
        "history": history,
        "expected SWA (running mean)": [sum(values[: i + 1]) / (i + 1) for i in range(4)],
        "expected EMA": ema_expected,
        "n_averaged": int(swa.n_averaged),
        # The wrapped copy lives in .module, and calling the wrapper calls it.
        "averaged model output for x=1": float(swa(torch.ones(1, 1)).detach()),
        "n_averaged is a buffer, saved with state_dict": "n_averaged" in swa.state_dict(),
    }


@dataclass
class AveragingStep:
    """One optimizer step of the noisy run, with the three sets of weights."""

    step: int
    lr: float
    loss: float  # training loss on this mini-batch
    # Validation loss and accuracy of "raw", "SWA" and "EMA" after this step.
    # SWA is absent until averaging starts.
    val_loss: dict[str, float] = field(default_factory=dict)
    val_accuracy: dict[str, float] = field(default_factory=dict)
    # All parameters flattened to one vector, per set of weights.
    weights: dict[str, torch.Tensor] = field(default_factory=dict)


def _flat(module: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in module.parameters()])


@demo(
    "SWA and EMA on a noisy training run",
    slow=True,
    fast={"steps": 60, "swa_start": 30},
)
@_one_thread_per_step
def swa_training(
    steps: int = 300,
    swa_start: int = 150,
    lr: float = 0.5,
    swa_lr: float = 0.2,
    ema_decay: float = 0.95,
    batch_size: int = 16,
    seed: int = 0,
    writer: SummaryWriter | None = None,
) -> Iterator[AveragingStep]:
    """Train with small batches and a large learning rate, and average the weights.

    Small batches make every step noisy, so the raw weights keep bouncing around
    a good region. Averaging cancels the bouncing: the SWA and EMA models have
    a steadier validation loss than the model they are averaged from, at the
    cost of one extra copy of the weights each.
    """
    x, y = data.moons(600, noise=0.3, seed=seed)
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(x), generator=g)
    train_x, train_y = x[order[:200]], y[order[:200]]
    val_x, val_y = x[order[200:]], y[order[200:]]

    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 2)
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    swa_model = swa_utils.AveragedModel(model)
    ema_model = swa_utils.AveragedModel(
        model, multi_avg_fn=swa_utils.get_ema_multi_avg_fn(ema_decay)
    )
    # Phase 1: an ordinary cosine decay. Phase 2: SWALR moves the lr to the
    # constant `swa_lr` and holds it there; SWA wants a steady, fairly high lr
    # so that the weights it averages explore the good region.
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(swa_start, 1), eta_min=swa_lr)
    swa_scheduler = swa_utils.SWALR(optimizer, swa_lr=swa_lr, anneal_epochs=10)

    for step in range(1, steps + 1):
        batch = torch.randint(0, len(train_x), (batch_size,), generator=g)
        optimizer.zero_grad()
        loss = loss_fn(model(train_x[batch]), train_y[batch])
        loss.backward()
        used_lr = optimizer.param_groups[0]["lr"]
        optimizer.step()

        # EMA follows the model from the first step; SWA only starts once the
        # model is in a good region, otherwise early bad weights spoil the mean.
        ema_model.update_parameters(model)
        if step > swa_start:
            swa_model.update_parameters(model)
            swa_scheduler.step()
        else:
            scheduler.step()

        evaluated = {"raw": model, "EMA": ema_model}
        if step > swa_start:
            evaluated["SWA"] = swa_model
        record = AveragingStep(step=step, lr=used_lr, loss=float(loss.detach()))
        with torch.no_grad():
            for name, module in evaluated.items():
                logits = module(val_x)
                record.val_loss[name] = float(loss_fn(logits, val_y))
                record.val_accuracy[name] = float((logits.argmax(1) == val_y).float().mean())
                record.weights[name] = _flat(module)
        if writer is not None:
            writer.add_scalar("train/loss", record.loss, step)
            writer.add_scalar("train/lr", record.lr, step)
            writer.add_scalars("val/loss", record.val_loss, step)
        yield record
    if writer is not None:
        writer.flush()


def project_weights(records: list[AveragingStep]) -> dict[str, torch.Tensor]:
    """Project the weight vectors of a run onto the two directions the raw model moved most in.

    The directions are the first two principal components of the raw trajectory
    during the averaging phase, centered on its mean, so the picture is "the
    cloud the raw weights bounce around in, and where the averages sit in it".
    """
    names = [name for name in ("raw", "SWA", "EMA") if any(name in r.weights for r in records)]
    first_swa = next((i for i, r in enumerate(records) if "SWA" in r.weights), 0)
    cloud = torch.stack([r.weights["raw"] for r in records[first_swa:]])
    center = cloud.mean(dim=0)
    # The right singular vectors of the centered cloud are its principal directions.
    _, _, directions = torch.linalg.svd(cloud - center, full_matrices=False)
    basis = directions[:2].T
    out = {}
    for name in names:
        points = torch.stack([r.weights[name] for r in records[first_swa:] if name in r.weights])
        out[name] = (points - center) @ basis
    return out


def summarize_averaging(records: list[AveragingStep], last: int = 50) -> list[dict[str, Any]]:
    """Mean and spread of the validation loss over the last steps, per set of weights."""
    rows = []
    tail = records[-last:]
    for name in ("raw", "SWA", "EMA"):
        values = torch.tensor([r.val_loss[name] for r in tail if name in r.val_loss])
        if len(values) == 0:
            continue
        rows.append(
            {
                "weights": name,
                "final validation loss": float(values[-1]),
                f"mean over the last {len(values)} steps": float(values.mean()),
                "standard deviation": float(values.std()) if len(values) > 1 else 0.0,
                "final validation accuracy": tail[-1].val_accuracy[name],
            }
        )
    return rows


@demo("update_bn: batch-norm statistics of an averaged model")
def update_bn_effect(steps: int = 80, lr: float = 0.5, seed: int = 0) -> dict[str, Any]:
    """Why an averaged model with BatchNorm needs one more pass over the data.

    BatchNorm's running mean and variance describe the activations produced by
    the weights they were collected with. The averaged model has other weights:
    by default its buffers are simply copied from the last model it was shown,
    so in eval mode it normalises with statistics that belong to a different
    network. `update_bn` recomputes them with one pass over the training data.
    """
    x, y = data.moons(400, noise=0.2, seed=seed)
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, 2))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    swa_model = swa_utils.AveragedModel(model)
    # The alternative: treat buffers like weights and average them as well.
    swa_with_buffers = swa_utils.AveragedModel(model, use_buffers=True)
    with _one_thread():
        for step in range(steps):
            # Small batches and a high lr: the last model is far from the average.
            batch = torch.randint(0, len(x), (32,), generator=g)
            optimizer.zero_grad()
            loss_fn(model(x[batch]), y[batch]).backward()
            optimizer.step()
            if step >= steps // 2:
                swa_model.update_parameters(model)
                swa_with_buffers.update_parameters(model)

    def evaluate(module: nn.Module) -> dict[str, float]:
        module.eval()
        with torch.no_grad():
            logits = module(x)
        return {
            "loss": float(loss_fn(logits, y)),
            "accuracy": float((logits.argmax(1) == y).float().mean()),
        }

    bn = swa_model.module[1]
    with torch.no_grad():
        # What the averaged first layer really feeds into its BatchNorm.
        activations = swa_model.module[0](x)
    true_mean, true_var = activations.mean(dim=0), activations.var(dim=0)

    def mismatch() -> dict[str, float]:
        return {
            "max |running_mean - true mean|": float((bn.running_mean - true_mean).abs().max()),
            "max |running_var - true variance|": float((bn.running_var - true_var).abs().max()),
        }

    out: dict[str, Any] = {
        "buffers equal the last model's (use_buffers=False)": bool(
            torch.equal(bn.running_mean, model[1].running_mean)
        ),
        "buffers equal the last model's (use_buffers=True)": bool(
            torch.equal(swa_with_buffers.module[1].running_mean, model[1].running_mean)
        ),
        "statistics before update_bn": mismatch(),
        "SWA model before update_bn": evaluate(swa_model),
    }
    # update_bn feeds the first element of each batch through the model in
    # train mode, so a loader of (input, target) pairs works as is. The whole
    # set goes in as one batch here: the data is sorted by class, and averaging
    # the variances of single-class batches would not give the overall variance.
    loader = DataLoader(TensorDataset(x, y), batch_size=len(x))
    swa_utils.update_bn(loader, swa_model)
    out["statistics after update_bn"] = mismatch()
    out["SWA model after update_bn"] = evaluate(swa_model)
    out["SWA model with use_buffers=True"] = evaluate(swa_with_buffers)
    out["last raw model"] = evaluate(model)
    return out
