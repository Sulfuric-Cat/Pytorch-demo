"""A convolution's per-sample gradient by hand, with the tensor utilities

From torch-tour opacus/02, Per-sample gradients. Runs on its own; needs opacus, torch.

Generated from src/torch_tour/ecosystem/opacus/t02_grad_samples.py by tools/snippets.py. Edit that file, not this one.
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
import opacus.utils.module_utils as module_utils
import opacus.utils.tensor_utils as tensor_utils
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


def shapes_images(
    n: int = 256, size: int = 16, noise: float = 0.1, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tiny grayscale images of three shapes (0 horizontal bar, 1 vertical bar, 2 square).

    Small enough for a CNN to learn in a second, and simple enough that the
    learned filters are recognisable as edge detectors.
    """
    g = _generator(seed)
    images = torch.zeros(n, 1, size, size)
    labels = torch.randint(0, 3, (n,), generator=g)
    for i, label in enumerate(labels.tolist()):
        r = int(torch.randint(2, size - 6, (1,), generator=g))
        c = int(torch.randint(2, size - 6, (1,), generator=g))
        if label == 0:
            images[i, 0, r : r + 2, 1 : size - 1] = 1.0
        elif label == 1:
            images[i, 0, 1 : size - 1, c : c + 2] = 1.0
        else:
            images[i, 0, r : r + 5, c : c + 5] = 1.0
    images += noise * torch.randn(images.shape, generator=g)
    return images.clamp(0, 1), labels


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


def small_cnn(seed: int = 0) -> nn.Sequential:
    """Conv -> GroupNorm -> ReLU -> Linear on 16x16 images.

    GroupNorm instead of BatchNorm: batch norm mixes the examples of a batch,
    so an example's gradient would depend on the others and could not be
    clipped on its own (opacus/04 shows the validator that enforces this).
    """
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Conv2d(1, 4, 3, padding=1),
        nn.GroupNorm(2, 4),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(4),
        nn.Flatten(),
        nn.Linear(4 * 4 * 4, 3),
    )


def conv_by_hand(batch: int = 4, seed: int = 0) -> dict[str, Any]:
    """How the hooks compute a Conv2d per-sample gradient without a loop.

    A convolution is a matrix product between the weight and the unfolded
    input patches (unfold2d). Its weight gradient for example n is then
    backprop_n @ patches_n^T, which einsum computes for all n at once from
    two tensors the hooks capture: the layer input (forward hook) and the
    gradient of its output (backward hook). calc_sample_norms then gives each
    example's gradient norm per parameter.
    """
    x, y = shapes_images(batch, seed=seed)
    model = opacus.GradSampleModule(small_cnn(seed))
    conv = model._module[0]
    captured: dict[str, torch.Tensor] = {}
    handles = [
        conv.register_forward_hook(lambda m, i, o: captured.__setitem__("input", i[0].detach())),
        conv.register_full_backward_hook(
            lambda m, gi, go: captured.__setitem__("backprops", go[0].detach())
        ),
    ]
    try:
        with one_thread(), quiet():
            nn.functional.cross_entropy(model(x), y).backward()
    finally:
        for h in handles:
            h.remove()
    patches = tensor_utils.unfold2d(
        captured["input"], kernel_size=(3, 3), padding=(1, 1), stride=(1, 1), dilation=(1, 1)
    )
    # backprops: (N, out, H*W); patches: (N, in*3*3, H*W). The batch size
    # factor undoes the mean reduction of the loss, as Opacus does.
    backprops = captured["backprops"].flatten(2) * batch
    by_hand = torch.einsum("noq,npq->nop", backprops, patches).reshape(
        conv.weight.grad_sample.shape
    )
    norms = tensor_utils.calc_sample_norms(
        [(n, p.grad_sample) for n, p in model.named_parameters()], flat=False
    )
    clone = module_utils.clone_module(model._module)
    return {
        "unfolded patches shape (N, C*k*k, positions)": tuple(patches.shape),
        "grad_sample shape": tuple(conv.weight.grad_sample.shape),
        "max |by hand - Opacus|": float((by_hand - conv.weight.grad_sample).abs().max()),
        "per-parameter sample norms (first example)": [float(n[0]) for n in norms],
        "clone_module gives an equal state dict": module_utils.are_state_dict_equal(
            clone.state_dict(), model._module.state_dict()
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(conv_by_hand())
