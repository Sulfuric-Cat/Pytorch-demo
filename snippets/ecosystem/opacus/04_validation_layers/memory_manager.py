"""BatchMemoryManager: large logical batches in small physical pieces

From torch-tour opacus/04, Validation, DP layers and memory. Runs on its own; needs opacus, torch.

Generated from src/torch_tour/ecosystem/opacus/t04_validation_layers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import functools
import math
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import opacus
import opacus.utils.batch_memory_manager as batch_memory
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter


def _generator(seed: int) -> torch.Generator:
    # A private Generator keeps the global RNG untouched, so calling a data
    # helper never changes the random numbers of the demo that called it.
    return torch.Generator().manual_seed(seed)


def moons(n: int = 400, noise: float = 0.15, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Two interleaving half circles: the classic non-linear 2-class problem."""
    g = _generator(seed)
    half = n // 2
    t = torch.rand(half, generator=g) * math.pi
    upper = torch.stack([torch.cos(t), torch.sin(t)], dim=1)
    lower = torch.stack([1 - torch.cos(t), 0.5 - torch.sin(t)], dim=1)
    x = torch.cat([upper, lower]) + noise * torch.randn(2 * half, 2, generator=g)
    y = torch.cat([torch.zeros(half), torch.ones(half)]).long()
    return x, y


DELTA = 1e-5


@contextlib.contextmanager
def one_thread() -> Iterator[None]:
    """Run tiny-model code on one thread and restore the setting afterwards.

    Per-sample gradients of a 2-D toy model are far too small for a thread
    pool to help, and on a busy machine the hand-offs make it much slower.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def one_thread_per_step(fn: Callable[..., Iterator[Any]]) -> Callable[..., Iterator[Any]]:
    """Run each step of a training generator in `one_thread`, restoring it before each yield."""

    @functools.wraps(fn)
    def stepwise(*args: Any, **kwargs: Any) -> Iterator[Any]:
        steps = fn(*args, **kwargs)
        while True:
            with one_thread():
                record = next(steps, None)
            if record is None:
                return
            yield record

    return stepwise


@contextlib.contextmanager
def quiet() -> Iterator[None]:
    """Silence Opacus's UserWarnings inside the block.

    Opacus warns that secure_mode is off (the default random generator is
    not cryptographically secure, fine for study but not for deployment) and
    about other informational matters on every make_private call.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


def moon_splits(n_train: int = 1000, seed: int = 0) -> dict[str, torch.Tensor]:
    """Two half moons with noise: train and validation sets."""
    x, y = moons(n_train, noise=0.15, seed=seed)
    x_val, y_val = moons(500, noise=0.15, seed=seed + 1000)
    return {"x": x, "y": y, "x_val": x_val, "y_val": y_val}


def mlp(seed: int = 0, hidden: int = 32) -> nn.Sequential:
    """2 -> hidden -> hidden -> 2 with tanh.

    Tanh instead of ReLU is a common choice for DP-SGD: clipped, noisy
    updates push ReLU units into the dead zone more easily.
    """
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2)
    )


def loader(x: torch.Tensor, y: torch.Tensor, batch_size: int, seed: int = 0) -> DataLoader:
    return DataLoader(
        TensorDataset(x, y),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )


def new_engine(accountant: str = "prv") -> Any:
    """A PrivacyEngine, created without its secure_mode warning."""
    with quiet():
        return opacus.PrivacyEngine(accountant=accountant)


@torch.no_grad()
def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    return float((model(x).argmax(1) == y).float().mean())


@dataclass
class DPStep:
    """One optimizer step of private training."""

    step: int
    epoch: int
    loss: float
    batch_size: int  # varies from step to step under Poisson sampling
    val_accuracy: float
    epsilon: float  # spent so far, for DELTA


@one_thread_per_step
def train_private(
    noise_multiplier: float = 1.0,
    max_grad_norm: float = 1.0,
    epochs: int = 8,
    batch_size: int = 25,
    lr: float = 0.5,
    accountant: str = "rdp",
    eval_every: int = 10,
    seed: int = 0,
    writer: SummaryWriter | None = None,
) -> Iterator[DPStep]:
    """make_private wraps the model, optimizer and data loader; the loop stays the same.

    The model becomes a GradSampleModule (it records per-example gradients),
    the optimizer a DPOptimizer (it clips and adds noise), and the loader
    samples with Poisson sampling (each example joins a batch with
    probability batch_size / N, which is what the accountant's analysis
    assumes). Epsilon is recomputed every `eval_every` steps: the "rdp"
    accountant is fast enough for a live curve, the default "prv" one is
    tighter but slower.
    """
    d = moon_splits(seed=seed)
    model = mlp(seed)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.5)
    engine = new_engine(accountant)
    with quiet():
        model, optimizer, train_loader = engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=loader(d["x"], d["y"], batch_size, seed),
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
            # A seeded generator makes the batches and the noise repeatable.
            noise_generator=torch.Generator().manual_seed(seed),
        )
    step, epsilon, val = 0, 0.0, accuracy(model, d["x_val"], d["y_val"])
    for epoch in range(1, epochs + 1):
        for xb, yb in train_loader:
            step += 1
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(xb), yb)
            # Opacus's backward hooks warn when the input needs no gradient,
            # which is the normal case for data.
            with quiet():
                loss.backward()
            optimizer.step()
            if step % eval_every == 0:
                val = accuracy(model, d["x_val"], d["y_val"])
                with quiet():
                    epsilon = (
                        float(engine.get_epsilon(DELTA)) if noise_multiplier > 0 else float("inf")
                    )
                if writer is not None:
                    writer.add_scalar("val/accuracy", val, step)
                    writer.add_scalar("privacy/epsilon", epsilon, step)
            if writer is not None:
                writer.add_scalar("train/loss", loss.item(), step)
            yield DPStep(step, epoch, loss.item(), len(yb), val, epsilon)
    if writer is not None:
        writer.flush()


def memory_manager(
    logical_batch: int = 200, max_physical: int = 64, epochs: int = 1, seed: int = 0
) -> dict[str, Any]:
    """Train with logical batches of ~200 while never holding more than 64 per-sample gradients.

    Per-sample gradients cost batch x parameters memory, so the batch DP-SGD
    wants for a good signal-to-noise ratio may not fit. BatchMemoryManager
    wraps the private data loader, splits each logical batch into physical
    ones, and makes the optimizer skip its step (accumulating instead) until
    the last piece. Clipping still happens per example, noise is added once
    per logical batch, and the accountant counts logical steps only.
    """
    d = moon_splits(seed=seed)
    model = mlp(seed)
    engine = new_engine("rdp")
    with quiet():
        model, optimizer, train_loader = engine.make_private(
            module=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.5),
            data_loader=DataLoader(TensorDataset(d["x"], d["y"]), batch_size=logical_batch),
            noise_multiplier=1.0,
            max_grad_norm=1.0,
            noise_generator=torch.Generator().manual_seed(seed),
        )
    physical = []
    with one_thread(), quiet():
        for _ in range(epochs):
            with batch_memory.BatchMemoryManager(
                data_loader=train_loader, max_physical_batch_size=max_physical, optimizer=optimizer
            ) as memory_safe_loader:
                for xb, yb in memory_safe_loader:
                    # optimizer.step() below only really steps after the last
                    # physical piece of a logical batch; the others accumulate.
                    physical.append(len(xb))
                    optimizer.zero_grad()
                    nn.functional.cross_entropy(model(xb), yb).backward()
                    optimizer.step()
    return {
        "physical batch sizes": physical,
        "largest physical batch": max(physical),
        "physical batches": len(physical),
        "optimizer steps counted by the accountant": sum(h[2] for h in engine.accountant.history),
        "logical batches per epoch (N / batch)": len(d["x"]) // logical_batch,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(memory_manager())
