"""Implementation flags: foreach, fused, differentiable, maximize, capturable

From torch-tour core/26, Optimizers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t26_optimizers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import inspect
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


def pick_device(prefer: str | None = None) -> torch.device:
    """Best device for a demo.

    `torch.accelerator` is the device-agnostic API: it reports whichever of
    cuda / mps / xpu / mtia this build and machine support, so the same code
    runs everywhere without an if-chain over backends.
    """
    if prefer and prefer != "auto":
        device = torch.device(prefer)
        if device.type != "cpu" and not _device_usable(device.type):
            raise Unavailable(
                f"Device {prefer!r} is not available on this machine.",
                "Choose 'auto' or 'cpu'.",
            )
        return device
    if torch.accelerator.is_available():
        return torch.accelerator.current_accelerator()  # type: ignore[return-value]
    return torch.device("cpu")


def _device_usable(kind: str) -> bool:
    if kind == "cuda":
        return torch.cuda.is_available()
    if kind == "mps":
        return torch.backends.mps.is_available()
    if kind == "xpu":
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    return acc is not None and acc.type == kind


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


def implementations() -> dict[str, Any]:
    """The same algorithm has up to three implementations, and they must agree.

    for-loop updates one tensor at a time, foreach batches all tensors into a
    few multi-tensor calls, fused does the whole update in one kernel. They are
    interchangeable in result; the choice is about speed and memory.
    """
    o = torch.optim
    classes = {
        "Adadelta": o.Adadelta,
        "Adafactor": o.Adafactor,
        "Adagrad": o.Adagrad,
        "Adam": o.Adam,
        "AdamW": o.AdamW,
        "Adamax": o.Adamax,
        "ASGD": o.ASGD,
        "LBFGS": o.LBFGS,
        "Muon": o.Muon,
        "NAdam": o.NAdam,
        "RAdam": o.RAdam,
        "RMSprop": o.RMSprop,
        "Rprop": o.Rprop,
        "SGD": o.SGD,
        "SparseAdam": o.SparseAdam,
    }
    flags = ("foreach", "fused", "differentiable", "maximize", "capturable")
    rows = []
    for name, cls in classes.items():
        accepted = inspect.signature(cls.__init__).parameters
        row: dict[str, Any] = {"algorithm": name} | {flag: flag in accepted for flag in flags}
        if "foreach" in accepted:
            # foreach=False forces the for-loop. With foreach=None, torch picks
            # foreach only on devices where it is known to be faster (CUDA and
            # other accelerators); on CPU the default is the for-loop.
            loop = _train_briefly(cls, foreach=False)
            row["max |foreach - for-loop|"] = float(
                (_train_briefly(cls, foreach=True) - loop).abs().max()
            )
            if "fused" in accepted:
                row["max |fused - for-loop|"] = float(
                    (_train_briefly(cls, fused=True) - loop).abs().max()
                )
        rows.append(row)

    # maximize=True flips the sign of the update: gradient ascent.
    up, down = nn.Parameter(torch.tensor(1.0)), nn.Parameter(torch.tensor(1.0))
    for p, maximize in ((up, True), (down, False)):
        optimizer = o.SGD([p], lr=0.1, maximize=maximize)
        p.square().backward()
        optimizer.step()

    # differentiable=True keeps the update in the autograd graph, so a later
    # loss can be differentiated with respect to the learning rate itself.
    lr = torch.tensor(0.1, requires_grad=True)
    w = torch.tensor([1.0, 2.0], requires_grad=True).clone()  # non-leaf: may be updated in place
    w.grad = 2 * w.detach()  # gradient of sum(w**2)
    o.SGD([w], lr=lr, differentiable=True).step()
    (hypergradient,) = torch.autograd.grad(w.square().sum(), lr)

    # capturable=True makes the step safe to capture in a CUDA graph or by
    # torch.compile. It is only allowed for parameters on an accelerator.
    device = pick_device()
    q = nn.Parameter(torch.tensor([1.0, 2.0], device=device))
    q.grad = torch.ones_like(q)
    try:
        o.Adam([q], lr=0.1, capturable=True).step()
        capturable = f"works on {device.type}"
    except AssertionError as err:
        capturable = f"refused on {device.type}: {err}"
    return {
        "flags": rows,
        "maximize: 1.0 after one step on x**2": {
            "maximize=True": float(up.detach()),
            "maximize=False": float(down.detach()),
        },
        "differentiable: d(loss after the step) / d(lr)": float(hypergradient),
        "capturable=True": capturable,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(implementations())
