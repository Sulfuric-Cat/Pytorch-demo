"""Train a tiny sequence model: predict the next value of a noisy sine

From torch-tour core/22, Recurrent layers, embeddings and sequences. Runs on its own; needs torch.

Generated from src/torch_tour/core/t22_recurrent.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn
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


def _make(kind: str, input_size: int, hidden_size: int, **kwargs: Any) -> nn.RNNBase:
    """Build one of the three recurrent layers by name. All derive from RNNBase."""
    layers = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}
    return layers[kind](input_size, hidden_size, **kwargs)


@contextlib.contextmanager
def single_thread() -> Iterator[None]:
    """Run the enclosed code on one intra-op thread, then restore the setting.

    The tensors in this topic's training demo are tiny. Splitting such work
    over a thread pool costs more than it saves, and on a machine whose cores
    are busy the pool's waiting threads can make a step tens of times slower.
    """
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        # Process-wide setting: put it back even if training is interrupted.
        torch.set_num_threads(saved)


class Forecaster(nn.Module):
    """A recurrent layer plus a linear read-out applied at every time step."""

    def __init__(self, kind: str, hidden_size: int) -> None:
        super().__init__()
        self.rnn = _make(kind, 1, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.rnn(x)
        return self.head(output)


def noisy_sines(
    n: int, steps: int, noise: float, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sine waves with random frequency and phase; the target is the next clean value."""
    t = torch.arange(steps + 1, dtype=torch.float32)
    freq = 0.15 + 0.35 * torch.rand(n, 1, generator=generator)
    phase = 2 * math.pi * torch.rand(n, 1, generator=generator)
    clean = torch.sin(freq * t + phase)
    noisy = clean + noise * torch.randn(n, steps + 1, generator=generator)
    return noisy[:, :-1, None], clean[:, 1:, None]


def train_forecaster(
    kind: str = "GRU",
    hidden_size: int = 32,
    steps: int = 300,
    lr: float = 0.01,
    noise: float = 0.1,
    seed: int = 0,
    device: str = "auto",
    writer: Any = None,
    result: dict[str, Any] | None = None,
) -> Iterator[Step]:
    """Fit a one-layer recurrent model with `training.fit`, one record per step.

    Each sequence has its own frequency, so the model cannot memorize one curve:
    it has to infer the frequency from the steps seen so far, which is why its
    error falls along the sequence. Pass a dict as `result` to receive the test
    predictions and two baselines when training ends.
    """
    g = torch.Generator().manual_seed(seed)
    # The model's initial weights come from the global RNG.
    torch.manual_seed(seed)
    target_device = pick_device(device)
    x, y = noisy_sines(256, 40, noise, g)
    x_test, y_test = noisy_sines(64, 40, noise, g)
    model = Forecaster(kind, hidden_size).to(target_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    with single_thread():
        yield from fit(
            model,
            nn.MSELoss(),
            optimizer,
            full_batch(x, y),
            steps=steps,
            writer=writer,
            device=target_device,
            # Recurrent models are the textbook case for exploding gradients;
            # clipping the global norm is the standard safeguard.
            clip_grad_norm=1.0,
        )
        if result is not None:
            model.eval()
            with torch.no_grad():
                prediction = model(x_test.to(target_device)).cpu()
            error = (prediction - y_test) ** 2
            result.update(
                {
                    "input": x_test[0, :, 0],
                    "target": y_test[0, :, 0],
                    "prediction": prediction[0, :, 0],
                    "test mse": float(error.mean()),
                    # Baseline 1: repeat the last (noisy) observation.
                    "mse of 'repeat the last value'": float(((x_test - y_test) ** 2).mean()),
                    # Baseline 2: always predict the mean of the targets (zero).
                    "mse of 'predict zero'": float((y_test**2).mean()),
                    # The model needs a few steps to lock on to the frequency.
                    "mse on steps 0-4": float(error[:, :5].mean()),
                    "mse on steps 20-39": float(error[:, 20:].mean()),
                }
            )


if __name__ == "__main__":
    from pprint import pprint

    # The demo is a generator: it yields as it goes. Print the last result.
    *_, result = train_forecaster()
    pprint(result)
