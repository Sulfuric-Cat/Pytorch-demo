"""Accuracy versus sparsity on a tiny model

From torch-tour core/25, Initialization, parametrization and pruning. Runs on its own; needs torch.

Generated from src/torch_tour/core/t25_init_parametrize.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import copy
import math
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn
from torch.nn.utils import prune
from torch.utils.tensorboard import SummaryWriter


def _generator(seed: int) -> torch.Generator:
    # A private Generator keeps the global RNG untouched, so calling a data
    # helper never changes the random numbers of the demo that called it.
    return torch.Generator().manual_seed(seed)


def spirals(
    n: int = 600, classes: int = 3, noise: float = 0.2, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleaved spiral arms: needs a deeper model than moons."""
    g = _generator(seed)
    per = n // classes
    xs, ys = [], []
    for c in range(classes):
        r = torch.linspace(0.05, 1.0, per)
        theta = (
            torch.linspace(0, 4, per)
            + c * 2 * math.pi / classes
            + noise * torch.randn(per, generator=g)
        )
        xs.append(torch.stack([r * torch.sin(theta), r * torch.cos(theta)], dim=1))
        ys.append(torch.full((per,), c))
    return torch.cat(xs), torch.cat(ys).long()


Batch = tuple[torch.Tensor, torch.Tensor]


@dataclass
class Step:
    """What happened in one optimizer step."""

    step: int
    loss: float
    lr: float
    grad_norm: float  # global L2 norm of all gradients, before any clipping
    seconds: float  # wall time since the loop started
    metrics: dict[str, float] = field(default_factory=dict)
    # Per-parameter gradient norms, only filled when `per_layer=True`.
    layer_grad_norms: dict[str, float] = field(default_factory=dict)


def full_batch(x: torch.Tensor, y: torch.Tensor) -> Iterator[Batch]:
    """The whole dataset as one batch, forever. Fine for the tiny datasets here."""
    while True:
        yield x, y


def grad_norm(parameters: Iterable[nn.Parameter]) -> float:
    """Global L2 norm over all gradients: a single number that shows exploding
    or vanishing gradients at a glance."""
    total = 0.0
    for p in parameters:
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return total**0.5


def fit(
    model: nn.Module,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    optimizer: torch.optim.Optimizer,
    batches: Iterable[Batch],
    *,
    steps: int,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    metrics: dict[str, Callable[[torch.Tensor, torch.Tensor], float]] | None = None,
    writer: SummaryWriter | None = None,
    device: torch.device | str | None = None,
    clip_grad_norm: float | None = None,
    per_layer: bool = False,
    histogram_every: int = 0,
) -> Iterator[Step]:
    """Train `model` for `steps` optimizer steps, yielding a `Step` after each.

    `batches` may be endless (see `cycle` and `full_batch`); the loop stops after
    `steps`. Pass a `writer` to log to TensorBoard.
    """
    device = torch.device(device) if device is not None else next(model.parameters()).device
    model.to(device).train()
    start = time.perf_counter()
    stream = iter(batches)

    for step in range(1, steps + 1):
        try:
            x, y = next(stream)
        except StopIteration:
            return
        # non_blocking only matters for pinned CPU memory going to an accelerator;
        # it is harmless otherwise, so the loop does not need to know the device type.
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        # set_to_none=True (the default) frees the gradient tensors instead of
        # zeroing them: less memory traffic, and optimizers skip untouched params.
        optimizer.zero_grad(set_to_none=True)
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()

        norm = grad_norm(model.parameters())
        layers = (
            {
                name: float(p.grad.norm())
                for name, p in model.named_parameters()
                if p.grad is not None
            }
            if per_layer
            else {}
        )
        if clip_grad_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
        optimizer.step()
        lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()  # after optimizer.step(), as the docs require

        with torch.no_grad():
            values = {name: float(fn(out.detach(), y)) for name, fn in (metrics or {}).items()}
        record = Step(
            step=step,
            loss=float(loss.detach()),
            lr=float(lr),
            grad_norm=norm,
            seconds=time.perf_counter() - start,
            metrics=values,
            layer_grad_norms=layers,
        )

        if writer is not None:
            writer.add_scalar("train/loss", record.loss, step)
            writer.add_scalar("train/lr", record.lr, step)
            writer.add_scalar("train/grad_norm", record.grad_norm, step)
            for name, value in values.items():
                writer.add_scalar(f"train/{name}", value, step)
            if histogram_every and step % histogram_every == 0:
                for name, p in model.named_parameters():
                    writer.add_histogram(f"weights/{name}", p.detach().cpu(), step)
        yield record

    if writer is not None:
        writer.flush()


def accuracy(logits: torch.Tensor, target: torch.Tensor) -> float:
    """Fraction of correct class predictions."""
    return float((logits.argmax(dim=-1) == target).float().mean())


@contextlib.contextmanager
def single_thread() -> Iterator[None]:
    """Run many tiny ops on one intra-op thread, then restore the setting.

    For matrices this small, a thread pool costs more than it saves, and on a
    busy machine its waiting threads can make the demo many times slower.
    """
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(saved)


def _classifier(seed: int) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3)
    )


def prune_accuracy(steps: int = 400, seed: int = 0) -> dict[str, Any]:
    """Train a small MLP on spirals, then prune more and more of it three ways.

    Global magnitude pruning ranks all weights together and removes the
    smallest; random pruning removes the same number at random; structured
    pruning removes whole hidden neurons (rows) by L2 norm. Small-magnitude
    weights contribute little, so magnitude pruning keeps accuracy far longer.
    """
    x, y = spirals(600, seed=seed)
    model = _classifier(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    with single_thread():
        for _ in fit(model, nn.CrossEntropyLoss(), optimizer, full_batch(x, y), steps=steps):
            pass
    model.eval()
    linears = lambda m: [layer for layer in m if isinstance(layer, nn.Linear)]  # noqa: E731
    levels = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]
    curves: dict[str, list[float]] = {
        "global L1 (magnitude)": [],
        "random (mean of 5 draws)": [],
        "neurons (L2 rows)": [],
    }
    torch.manual_seed(seed)
    with torch.no_grad():
        for amount in levels:
            magnitude, neurons = copy.deepcopy(model), copy.deepcopy(model)
            prune.global_unstructured(
                [(m, "weight") for m in linears(magnitude)],
                pruning_method=prune.L1Unstructured,
                amount=amount,
            )
            # The output layer keeps its rows: removing one would delete a class.
            for m in linears(neurons)[:-1]:
                prune.ln_structured(m, "weight", amount=amount, n=2, dim=0)
            curves["global L1 (magnitude)"].append(accuracy(magnitude(x), y))
            curves["neurons (L2 rows)"].append(accuracy(neurons(x), y))
            # Random masks vary a lot from draw to draw; average a few.
            draws = []
            for _ in range(5):
                random = copy.deepcopy(model)
                for m in linears(random):
                    prune.random_unstructured(m, "weight", amount=amount)
                draws.append(accuracy(random(x), y))
            curves["random (mean of 5 draws)"].append(sum(draws) / len(draws))
    return {"sparsity": levels, "accuracy": curves, "chance": 1 / 3}


if __name__ == "__main__":
    from pprint import pprint

    pprint(prune_accuracy())
