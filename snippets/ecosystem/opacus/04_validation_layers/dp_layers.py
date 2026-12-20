"""DP layers equal their torch counterparts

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
import opacus.layers as layers
import opacus.utils.packed_sequences as packed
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


def dp_layers(seq_len: int = 6, batch: int = 4, seed: int = 0) -> dict[str, Any]:
    """Load a torch layer's weights into the DP layer and compare outputs.

    The DP layers keep torch's parameter names (via RenameParamsMixin), so a
    torch state dict loads directly. They compute the same function, and
    GradSampleModule can record their per-sample gradients. One finding:
    DPMultiheadAttention in Opacus 1.6.0 matches nn.MultiheadAttention with
    batch_first=False, but with batch_first=True and more than one head it
    reshapes the heads' outputs in the wrong order, so its output differs.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, seq_len, 3, generator=g)
    rows = []
    for torch_cls, dp_cls in (
        (nn.LSTM, layers.DPLSTM),
        (nn.GRU, layers.DPGRU),
        (nn.RNN, layers.DPRNN),
    ):
        torch.manual_seed(seed)
        reference = torch_cls(3, 5, num_layers=2, batch_first=True)
        private = dp_cls(3, 5, num_layers=2, batch_first=True)
        private.load_state_dict(reference.state_dict())
        rows.append(
            {
                "layer": dp_cls.__name__,
                "max |output difference|": float(
                    (reference(x)[0] - private(x)[0]).abs().max().detach()
                ),
                "max |per-sample grad - loop|": _grad_sample_error(
                    private, x, lambda m, inp: m(inp)[0]
                ),
            }
        )
    for batch_first in (False, True):
        torch.manual_seed(seed)
        reference = nn.MultiheadAttention(8, 2, batch_first=batch_first)
        private = layers.DPMultiheadAttention(8, 2, batch_first=batch_first)
        private.load_state_dict(reference.state_dict())
        q = torch.randn(batch, seq_len, 8, generator=g)
        if not batch_first:
            q = q.transpose(0, 1)
        out_ref, w_ref = reference(q, q, q)
        out_dp, w_dp = private(q, q, q)
        rows.append(
            {
                "layer": f"DPMultiheadAttention (batch_first={batch_first})",
                "max |output difference|": float((out_ref - out_dp).abs().max().detach()),
                "max |attention weight difference|": float((w_ref - w_dp).abs().max().detach()),
                "max |per-sample grad - loop|": _grad_sample_error(
                    private, q, lambda m, inp: m(inp, inp, inp)[0], batch_first=batch_first
                ),
            }
        )
    # Packed sequences: DPLSTM accepts them, and compute_seq_lengths recovers
    # each sequence's length from the packed batch_sizes.
    lengths = [6, 4, 3, 1]
    packed_x = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True)
    return {
        "rows": rows,
        "packed batch_sizes": packed_x.batch_sizes.tolist(),
        "compute_seq_lengths": packed.compute_seq_lengths(packed_x.batch_sizes),
    }


def _grad_sample_error(
    module: nn.Module, x: torch.Tensor, call: Any, batch_first: bool = True
) -> float:
    """Largest difference between Opacus's per-sample gradients and a per-example loop.

    `x` is in the layer's own layout; `batch_first` tells Opacus (and the
    loop) which dimension holds the examples.
    """
    params = list(module.parameters())
    dim = 0 if batch_first else 1
    wrapped = opacus.GradSampleModule(module, batch_first=batch_first, loss_reduction="sum")
    with quiet(), one_thread():
        call(wrapped, x).pow(2).sum().backward()
        stored = [p.grad_sample.detach().clone() for p in params]
        # Without the hooks the loop below is plain autograd.
        wrapped.remove_hooks()
        worst = 0.0
        for i in range(x.shape[dim]):
            example = x.narrow(dim, i, 1)
            grads = torch.autograd.grad(call(module, example).pow(2).sum(), params)
            for s, g in zip(stored, grads, strict=True):
                worst = max(worst, float((s[i] - g).abs().max()))
    return worst


if __name__ == "__main__":
    from pprint import pprint

    pprint(dp_layers())
