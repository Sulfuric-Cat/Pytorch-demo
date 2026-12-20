"""Ghost clipping: the same gradient without per-sample gradients

From torch-tour opacus/05, Fast gradient clipping and distributed DP. Runs on its own; needs opacus, torch.

Generated from src/torch_tour/ecosystem/opacus/t05_fast_clipping.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import functools
import math
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import opacus
import opacus.optimizers as optimizers
import opacus.utils.fast_gradient_clipping_utils as fgc_utils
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


def wide_mlp(seed: int = 0, width: int = 256) -> nn.Sequential:
    """A wider MLP, where per-sample gradients take real memory."""
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(2, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 2)
    )


def _bytes(tensors: list[torch.Tensor | None]) -> int:
    return sum(t.numel() * t.element_size() for t in tensors if t is not None)


def ghost_clipping(
    batch: int = 64, width: int = 256, max_grad_norm: float = 0.1, seed: int = 0
) -> dict[str, Any]:
    """Compare the clipped, summed gradient of three paths with noise switched off.

    Standard: GradSampleModule stores p.grad_sample for every parameter,
    DPOptimizer clips and sums. Fast gradient clipping:
    GradSampleModuleFastGradientClipping only keeps per-sample norms
    (p._norm_sample); with `use_ghost_clipping=True` it computes the norms of
    linear layers from activations and output gradients alone. The loss
    must be wrapped in DPLossFastGradientClipping, whose backward first gets
    the norms, then backpropagates again with each example's loss scaled by
    its clipping factor.
    """
    d = moon_splits(seed=seed)
    x, y = d["x"][:batch], d["y"][:batch]
    rows, grads = [], {}
    with one_thread(), quiet():
        model = opacus.GradSampleModule(wide_mlp(seed, width))
        optimizer = optimizers.DPOptimizer(
            torch.optim.SGD(model.parameters(), lr=0.1),
            noise_multiplier=0.0,
            max_grad_norm=max_grad_norm,
            expected_batch_size=batch,
        )
        start = time.perf_counter()
        nn.functional.cross_entropy(model(x), y).backward()
        held = _bytes([p.grad_sample for p in model.parameters()])
        optimizer.pre_step()
        grads["standard"] = torch.cat([p.grad.flatten() for p in model.parameters()])
        rows.append(
            {
                "path": "GradSampleModule + DPOptimizer",
                "per-sample state held (bytes)": held,
                "seconds": time.perf_counter() - start,
            }
        )
        for ghost in (False, True):
            model = opacus.GradSampleModuleFastGradientClipping(
                wide_mlp(seed, width), max_grad_norm=max_grad_norm, use_ghost_clipping=ghost
            )
            optimizer = optimizers.DPOptimizerFastGradientClipping(
                torch.optim.SGD(model.parameters(), lr=0.1),
                noise_multiplier=0.0,
                max_grad_norm=max_grad_norm,
                expected_batch_size=batch,
            )
            criterion = fgc_utils.DPLossFastGradientClipping(
                model, optimizer, nn.CrossEntropyLoss()
            )
            start = time.perf_counter()
            loss = criterion(model(x), y)
            # The criterion returns a DPTensorFastGradientClipping, whose
            # backward runs the two passes.
            loss_type = type(loss).__name__
            loss.backward()
            held = _bytes([getattr(p, "_norm_sample", None) for p in model.parameters()])
            held += _bytes([getattr(p, "grad_sample", None) for p in model.parameters()])
            optimizer.pre_step()
            name = "ghost clipping" if ghost else "fast clipping, no ghost"
            grads[name] = torch.cat([p.grad.flatten() for p in model.parameters()])
            rows.append(
                {
                    "path": f"GradSampleModuleFastGradientClipping ({name})",
                    "per-sample state held (bytes)": held,
                    "seconds": time.perf_counter() - start,
                    "loss type": loss_type,
                }
            )
    for row, key in zip(rows, grads, strict=True):
        row["max |gradient - standard|"] = float((grads[key] - grads["standard"]).abs().max())
    return {
        "rows": rows,
        "parameters": grads["standard"].numel(),
        "batch": batch,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(ghost_clipping())
