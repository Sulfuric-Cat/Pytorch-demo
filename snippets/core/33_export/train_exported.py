"""Training an exported program

From torch-tour core/33, torch.export. Runs on its own; needs torch.

Generated from src/torch_tour/core/t33_export.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.export import Dim
from torch.utils.tensorboard import SummaryWriter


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


def train_exported(
    steps: int = 60, lr: float = 0.02, writer: SummaryWriter | None = None
) -> Iterator[Step]:
    """Export in train mode, then optimize the exported module's own parameters.

    The default export output is the Training IR: dropout and batch norm are in
    the graph in the mode the module had at export time, and autograd works on it.
    """
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(2, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Dropout(0.1), nn.Linear(16, 1)
    ).train()
    x = torch.randn(128, 2)
    y = x[:, :1] * x[:, 1:]
    ep = torch.export.export(model, (x,), dynamic_shapes=({0: Dim("batch")},))
    # ep.module() owns copies of the parameters as real nn.Parameters. Its mode
    # is fixed: calling .train() or .eval() on it raises NotImplementedError.
    trainable = ep.module()
    optimizer = torch.optim.Adam(trainable.parameters(), lr=lr)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(trainable(x), y)
        loss.backward()
        norm = grad_norm(trainable.parameters())
        optimizer.step()
        if writer is not None:
            writer.add_scalar("train/loss", loss.item(), step)
        yield Step(
            step=step,
            loss=loss.item(),
            lr=lr,
            grad_norm=norm,
            seconds=time.perf_counter() - start,
            # The batch norm counter is a buffer of the exported module and
            # advances with every call, as it would in the original.
            metrics={"bn batches tracked": float(trainable.get_buffer("1.num_batches_tracked"))},
        )
    if writer is not None:
        writer.flush()


if __name__ == "__main__":
    from pprint import pprint

    # The demo is a generator: it yields as it goes. Print the last result.
    *_, result = train_exported()
    pprint(result)
