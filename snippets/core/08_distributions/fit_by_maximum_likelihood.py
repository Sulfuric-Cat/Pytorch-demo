"""Fitting parameters by maximizing log_prob

From torch-tour core/08, Probability distributions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t08_distributions.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributions as D
from torch import nn
from torch.distributions.constraint_registry import transform_to
from torch.utils.tensorboard import SummaryWriter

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


class GammaModel(nn.Module):
    """A Gamma distribution with learnable parameters.

    The optimizer sees two unconstrained numbers; `transform_to` maps them to
    the positive values Gamma requires, so no step can leave the valid region.
    """

    def __init__(self) -> None:
        super().__init__()
        self.raw = nn.Parameter(torch.zeros(2))
        self.to_positive = transform_to(D.Gamma.arg_constraints["concentration"])

    def distribution(self) -> D.Gamma:
        concentration, rate = self.to_positive(self.raw)
        return D.Gamma(concentration, rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.distribution().log_prob(x)


def fit_by_maximum_likelihood(
    steps: int = 300,
    lr: float = 0.05,
    n: int = 500,
    concentration: float = 3.0,
    rate: float = 2.0,
    seed: int = 0,
    writer: Any = None,
) -> Iterator[Step]:
    """Recover the parameters of a Gamma distribution from `n` samples.

    Maximum likelihood is gradient descent on -mean(log_prob(data)). Each
    yielded step carries the current parameter estimates in `metrics`.
    """
    torch.manual_seed(seed)
    data = D.Gamma(concentration, rate).sample((n,))
    model = GammaModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    def estimate(index: int):
        return lambda out, target: float(model.to_positive(model.raw.detach())[index])

    yield from fit(
        model,
        # The model returns log-likelihoods; the "target" is the data itself.
        lambda log_prob, _: -log_prob.mean(),
        optimizer,
        full_batch(data, data),
        steps=steps,
        metrics={"concentration": estimate(0), "rate": estimate(1)},
        writer=writer,
        device="cpu",
    )


if __name__ == "__main__":
    from pprint import pprint

    # The demo is a generator: it yields as it goes. Print the last result.
    *_, result = fit_by_maximum_likelihood()
    pprint(result)
