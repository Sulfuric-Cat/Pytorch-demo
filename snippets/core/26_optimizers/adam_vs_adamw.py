"""Weight decay: Adam versus AdamW

From torch-tour core/26, Optimizers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t26_optimizers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from typing import Any

import torch
from torch import nn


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


def _train_briefly(
    cls: type[torch.optim.Optimizer], steps: int = 5, **options: Any
) -> torch.Tensor:
    """A few steps on a fixed tiny problem; returns all parameters as one vector."""
    g = torch.Generator().manual_seed(0)
    model = nn.Sequential(nn.Linear(6, 12), nn.Tanh(), nn.Linear(12, 3))
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    x, y = torch.randn(32, 6, generator=g), torch.randn(32, 3, generator=g)
    optimizer = cls(model.parameters(), **options)
    with _one_thread():
        for _ in range(steps):
            optimizer.zero_grad()
            nn.functional.mse_loss(model(x), y).backward()
            optimizer.step()
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def adam_vs_adamw(lr: float = 0.01, weight_decay: float = 0.1, steps: int = 50) -> dict[str, Any]:
    """The same `weight_decay` number means two different things.

    Adam adds `weight_decay * w` to the gradient (L2 regularisation), and then
    divides by its running gradient scale like any other gradient. AdamW
    subtracts `lr * weight_decay * w` from the weight directly. With a loss
    gradient of zero the difference is stark: Adam shrinks the weight by about
    `lr` per step whatever `weight_decay` is, AdamW by the factor
    `1 - lr * weight_decay`.
    """

    def decay_only(make: Callable[[list[nn.Parameter]], torch.optim.Optimizer]) -> list[float]:
        w = nn.Parameter(torch.tensor([1.0]))
        optimizer = make([w])
        values = [1.0]
        for _ in range(steps):
            w.grad = torch.zeros_like(w)  # the loss does not depend on w at all
            optimizer.step()
            values.append(float(w.detach()))
        return values

    curves = {}
    for wd in (weight_decay, weight_decay / 100):
        curves[f"Adam, weight_decay={wd:g}"] = decay_only(
            lambda params, wd=wd: torch.optim.Adam(params, lr=lr, weight_decay=wd)
        )
        curves[f"AdamW, weight_decay={wd:g}"] = decay_only(
            lambda params, wd=wd: torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        )

    # Adam can also do the decoupled form; AdamW is exactly that.
    a = _train_briefly(torch.optim.AdamW, lr=lr, weight_decay=weight_decay)
    b = _train_briefly(
        torch.optim.Adam, lr=lr, weight_decay=weight_decay, decoupled_weight_decay=True
    )
    c = _train_briefly(torch.optim.Adam, lr=lr, weight_decay=weight_decay)
    return {
        "curves": curves,
        "final": {name: values[-1] for name, values in curves.items()},
        "AdamW closed form (1 - lr*wd)^steps": (1 - lr * weight_decay) ** steps,
        "Adam closed form, about 1 - lr*steps": 1 - lr * steps,
        "Adam(decoupled_weight_decay=True) equals AdamW": bool(torch.equal(a, b)),
        "max |Adam - AdamW| on a real problem": float((a - c).abs().max()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(adam_vs_adamw())
