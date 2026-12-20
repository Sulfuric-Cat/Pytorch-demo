"""float32 and autocast training side by side

From torch-tour core/30, Automatic mixed precision. Runs on its own; needs torch.

Generated from src/torch_tour/core/t30_amp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import functools
import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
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


def cycle(batches: Iterable[Batch]) -> Iterator[Batch]:
    """Repeat a finite iterable of batches forever (re-iterating it each epoch,
    so a DataLoader reshuffles)."""
    while True:
        yield from batches


def accuracy(logits: torch.Tensor, target: torch.Tensor) -> float:
    """Fraction of correct class predictions."""
    return float((logits.argmax(dim=-1) == target).float().mean())


@contextlib.contextmanager
def _one_thread() -> Iterator[None]:
    """Run the enclosed small-model code on a single thread, then restore the count.

    For tensors this small, handing work to the thread pool costs more than the
    arithmetic, and on a busy machine those hand-offs can stall for seconds.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _one_thread_per_step(fn: Callable[..., Iterator[Any]]) -> Callable[..., Iterator[Any]]:
    """Make a training generator compute each step inside `_one_thread`.

    The count is restored before every `yield`, so code that consumes the
    records never sees the changed setting.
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


def _low_dtype(device: torch.device, dtype: str) -> torch.dtype:
    """The autocast dtype: the device's default, or the one asked for by name."""
    if dtype == "default":
        # float16 for CUDA, XPU and MPS, bfloat16 for CPU.
        return torch.get_autocast_dtype(device.type)
    return {"bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]


def _mlp(width: int, seed: int) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(2, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 3)
    )


@dataclass
class AmpStep:
    """One step of two identical models, one in float32 and one under autocast."""

    step: int
    loss_float32: float
    loss_autocast: float
    accuracy_float32: float
    accuracy_autocast: float
    # Largest difference between the two models' weights so far.
    weight_gap: float
    # Only set by the GradScaler demo.
    scale: float | None = None
    skipped: bool | None = None


@_one_thread_per_step
def autocast_training(
    steps: int = 200,
    dtype: str = "bfloat16",
    width: int = 64,
    lr: float = 0.01,
    seed: int = 0,
    writer: SummaryWriter | None = None,
) -> Iterator[AmpStep]:
    """Two copies of one MLP, same data, same order; one runs its forward pass under autocast.

    This is the CPU form of mixed-precision training: no GradScaler, because
    bfloat16 has float32's range. The model, optimizer and gradients stay
    float32; only the forward pass (and the loss) sits inside the region.
    """
    x, y = spirals(600, noise=0.2, seed=seed)
    low = _low_dtype(torch.device("cpu"), dtype)
    reference, mixed = _mlp(width, seed), _mlp(width, seed)
    optimizers = [torch.optim.Adam(m.parameters(), lr=lr) for m in (reference, mixed)]
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    batches = cycle(loader)
    for step in range(1, steps + 1):
        xb, yb = next(batches)
        results = []
        for model, optimizer, on in (
            (reference, optimizers[0], False),
            (mixed, optimizers[1], True),
        ):
            optimizer.zero_grad()
            with torch.autocast("cpu", dtype=low, enabled=on):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            # Outside the region; gradients arrive in float32 because the
            # parameters are float32.
            loss.backward()
            optimizer.step()
            results.append((float(loss.detach()), accuracy(logits.float(), yb)))
        gap = max(
            float((a - b).detach().abs().max())
            for a, b in zip(reference.parameters(), mixed.parameters(), strict=True)
        )
        if writer is not None:
            writer.add_scalars("loss", {"float32": results[0][0], "autocast": results[1][0]}, step)
            writer.add_scalar("weight_gap", gap, step)
        yield AmpStep(step, results[0][0], results[1][0], results[0][1], results[1][1], gap)


if __name__ == "__main__":
    from pprint import pprint

    # The demo is a generator: it yields as it goes. Print the last result.
    *_, result = autocast_training()
    pprint(result)
