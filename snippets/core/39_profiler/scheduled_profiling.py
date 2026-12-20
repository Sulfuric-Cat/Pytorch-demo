"""schedule: profile some steps of a training loop

From torch-tour core/39, Profiler. Runs on its own; needs torch.

Generated from src/torch_tour/core/t39_profiler.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.profiler import ProfilerAction, ProfilerActivity, profile
from torch.utils.tensorboard import SummaryWriter


def _generator(seed: int) -> torch.Generator:
    # A private Generator keeps the global RNG untouched, so calling a data
    # helper never changes the random numbers of the demo that called it.
    return torch.Generator().manual_seed(seed)


def blobs(
    n: int = 300, classes: int = 3, dim: int = 2, spread: float = 0.6, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gaussian clusters with centers on a circle (in the first two dimensions)."""
    g = _generator(seed)
    per = n // classes
    angles = torch.arange(classes) * 2 * math.pi / classes
    centers = torch.zeros(classes, dim)
    centers[:, 0], centers[:, 1] = 2 * torch.cos(angles), 2 * torch.sin(angles)
    x = torch.cat(
        [centers[c] + spread * torch.randn(per, dim, generator=g) for c in range(classes)]
    )
    y = torch.arange(classes).repeat_interleave(per)
    return x, y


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


def scheduled_profiling(
    steps: int = 12,
    wait: int = 1,
    warmup: int = 1,
    active: int = 2,
    repeat: int = 2,
    skip_first: int = 1,
    writer: Any = None,
) -> Iterator[dict[str, Any]]:
    """Profile `active` steps out of every cycle of a real training loop.

    Profiling every step of a long run would produce gigabytes of trace and slow
    training down. A schedule records short windows instead; the handler passed
    as on_trace_ready is called at the end of each window.
    """
    x, y = blobs(n=120, classes=3)
    model = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 3))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    plan = torch.profiler.schedule(
        wait=wait, warmup=warmup, active=active, repeat=repeat, skip_first=skip_first
    )
    windows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as folder:
        # The handler writes one Chrome trace per window into the folder, named
        # <worker>.<timestamp>.pt.trace.json. Pass a distinct worker_name per
        # process in distributed runs so that the files do not overwrite each other.
        save = torch.profiler.tensorboard_trace_handler(folder, worker_name="tour")

        def on_trace_ready(prof: profile) -> None:
            top = max(prof.key_averages(), key=lambda e: e.self_cpu_time_total)
            windows.append({"ready at step": prof.step_num, "top operator": top.key})
            save(prof)

        with profile(
            activities=[ProfilerActivity.CPU], schedule=plan, on_trace_ready=on_trace_ready
        ) as prof:
            loop = fit(
                model,
                nn.functional.cross_entropy,
                optimizer,
                full_batch(x, y),
                steps=steps,
                writer=writer,
            )
            for record in loop:
                # The action the schedule chose for the step that just ran.
                action = plan(record.step - 1)
                # step() tells the profiler that one iteration ended. Without it
                # the schedule never advances and nothing is recorded.
                prof.step()
                files = sorted(p.name for p in Path(folder).iterdir())
                yield {
                    "step": record.step,
                    "loss": record.loss,
                    "action": action.name,
                    "recording": action in (ProfilerAction.RECORD, ProfilerAction.RECORD_AND_SAVE),
                    "windows": list(windows),
                    "trace files": len(files),
                    "last file": files[-1] if files else "",
                }


if __name__ == "__main__":
    from pprint import pprint

    # The demo is a generator: it yields as it goes. Print the last result.
    *_, result = scheduled_profiling()
    pprint(result)
