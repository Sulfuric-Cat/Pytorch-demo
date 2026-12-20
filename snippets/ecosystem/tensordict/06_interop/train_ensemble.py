"""Training an EnsembleModule

From torch-tour tensordict/06, Functional calls, vmap, compile and sharing between processes. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t06_interop.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import tensordict
import tensordict.nn as tdn
import torch
from torch import nn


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


def grad_norm(parameters: Iterable[nn.Parameter]) -> float:
    """Global L2 norm over all gradients: a single number that shows exploding
    or vanishing gradients at a glance."""
    total = 0.0
    for p in parameters:
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return total**0.5


@dataclass
class EnsembleStep(Step):
    """A training step, plus every member's prediction on a grid every 25 steps (else None)."""

    curves: dict[str, Any] | None = None


def train_ensemble(
    copies: int = 5, steps: int = 200, lr: float = 3e-2, seed: int = 0, writer: Any = None
) -> Iterator[EnsembleStep]:
    """Several independently initialised copies, trained together with one vmapped call.

    EnsembleModule stacks `copies` freshly initialised weight sets and runs
    them with torch.vmap, so every output gets a leading dimension of size
    `copies`. Trained on the same few points, the members agree where there
    is data and disagree away from it: their spread is a cheap estimate of
    the model's uncertainty.
    """
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    # Two clusters of points with a gap between them.
    x = torch.cat(
        [torch.rand(12, 1, generator=g) * 0.8 - 3.0, torch.rand(12, 1, generator=g) * 0.8 + 1.8]
    )
    data = tensordict.TensorDict(
        x=x, y=torch.sin(x) + 0.05 * torch.randn(24, 1, generator=g), batch_size=[24]
    )
    member = tdn.TensorDictModule(
        nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 1)),
        in_keys=["x"],
        out_keys=["y_hat"],
    )
    ensemble = tdn.EnsembleModule(member, num_copies=copies)
    # params_td holds the stacked copies; it is a TensorDictParams, so the
    # optimizer sees them. (parameters() would also list `member`'s own unused
    # weights, which would only waste optimizer state.)
    optimizer = torch.optim.Adam(ensemble.params_td.parameters(), lr=lr)
    grid = tensordict.TensorDict(x=torch.linspace(-4, 4, 120)[:, None], batch_size=[120])
    start = time.perf_counter()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        out = ensemble(data.clone())
        # y_hat is (copies, 24, 1): the target broadcasts over the copies.
        loss = ((out["y_hat"] - data["y"]) ** 2).mean()
        loss.backward()
        norm = grad_norm(ensemble.params_td.parameters())
        optimizer.step()
        curves = None
        if step == steps or step % 25 == 0:
            with torch.no_grad():
                pred = ensemble(grid.clone())["y_hat"][..., 0]
            curves = {
                "x": grid["x"][:, 0],
                "members": pred,
                "data_x": x[:, 0],
                "data_y": data["y"][:, 0],
            }
        record = EnsembleStep(
            step=step,
            loss=float(loss.detach()),
            lr=lr,
            grad_norm=norm,
            seconds=time.perf_counter() - start,
            curves=curves,
        )
        if writer is not None:
            writer.add_scalar("train/mse", record.loss, step)
        yield record
    if writer is not None:
        writer.flush()


if __name__ == "__main__":
    from pprint import pprint

    # The demo is a generator: it yields as it goes. Print the last result.
    *_, result = train_ensemble()
    pprint(result)
