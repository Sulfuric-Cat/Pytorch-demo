"""Optimizing a complex parameter

From torch-tour core/09, Complex numbers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t09_complex.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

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


def _complex_optimizer(name: str, params: list[torch.Tensor], lr: float) -> torch.optim.Optimizer:
    if name == "SGD":
        return torch.optim.SGD(params, lr=lr)
    if name == "SGD with momentum":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    return torch.optim.Adam(params, lr=lr)


def optimize_complex_parameter(
    steps: int = 60,
    lr: float = 0.1,
    optimizer: str = "SGD",
    target_re: float = 0.5,
    target_im: float = 1.5,
    writer: Any = None,
) -> Iterator[Step]:
    """Learn one complex weight w so that w * a matches b = target * a.

    The loss mean(|w*a - b|^2) is real, its gradient is the complex number
    from the previous demo, and a stock optimizer walks w across the complex
    plane. Each yielded step carries w's real and imaginary part in `metrics`.
    """
    g = torch.Generator().manual_seed(0)
    a = torch.randn(64, dtype=torch.complex64, generator=g)
    b = complex(target_re, target_im) * a
    w = nn.Parameter(torch.zeros((), dtype=torch.complex64))
    opt = _complex_optimizer(optimizer, [w], lr)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        opt.zero_grad()
        # mse_loss is not implemented for complex input, hence the explicit form.
        loss = (w * a - b).abs().pow(2).mean()
        loss.backward()
        # The loop is written out because training.fit computes a real-valued
        # gradient norm; vector_norm handles the complex gradient.
        norm = float(torch.linalg.vector_norm(w.grad))
        opt.step()
        record = Step(
            step=step,
            loss=loss.item(),
            lr=lr,
            grad_norm=norm,
            seconds=time.perf_counter() - start,
            metrics={"re": w.detach().real.item(), "im": w.detach().imag.item()},
        )
        if writer is not None:
            writer.add_scalar("train/loss", record.loss, step)
            writer.add_scalar("train/w_re", record.metrics["re"], step)
            writer.add_scalar("train/w_im", record.metrics["im"], step)
        yield record


if __name__ == "__main__":
    from pprint import pprint

    # The demo is a generator: it yields as it goes. Print the last result.
    *_, result = optimize_complex_parameter()
    pprint(result)
