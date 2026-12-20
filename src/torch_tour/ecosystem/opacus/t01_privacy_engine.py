"""opacus/01 · DP-SGD with PrivacyEngine.

Differential privacy bounds how much a trained model can reveal about any
single training example. DP-SGD gets there by clipping every example's
gradient to a maximum norm and adding Gaussian noise to their sum, and an
accountant turns the noise level, the sampling rate and the number of steps
into a privacy budget (epsilon, delta). Opacus does all of this behind one
call, `PrivacyEngine.make_private`. This topic trains a small classifier
privately, watches epsilon grow with every step, and measures what privacy
costs in accuracy.

Docs: https://opacus.ai/api/privacy_engine.html
      https://opacus.ai/tutorials/
      https://arxiv.org/abs/1607.00133
"""

from __future__ import annotations

import contextlib
import functools
import tempfile
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from torch_tour import data
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

opacus = optional_import("opacus")

API = "https://opacus.ai/api/"


def doc(page: str, name: str = "") -> str:
    """Opacus has no Sphinx inventory: links point at the page (and anchor) by hand."""
    return API + page + (f"#{name}" if name else "")


_PE = "opacus.privacy_engine.PrivacyEngine"

TOPIC = Topic(
    id="opacus/01",
    title="DP-SGD with PrivacyEngine",
    summary=(
        "make_private and make_private_with_epsilon on a small classifier, private training "
        "with live accuracy and epsilon, the privacy-utility trade-off over several noise "
        "multipliers, get_epsilon, and saving and loading a private training checkpoint."
    ),
    requires=("lib:opacus",),
    apis=(
        Api("opacus.PrivacyEngine", url=doc("privacy_engine.html", _PE)),
        Api(
            "opacus.PrivacyEngine.make_private",
            url=doc("privacy_engine.html", f"{_PE}.make_private"),
        ),
        Api(
            "opacus.PrivacyEngine.make_private_with_epsilon",
            url=doc("privacy_engine.html", f"{_PE}.make_private_with_epsilon"),
        ),
        Api(
            "opacus.PrivacyEngine.get_epsilon", url=doc("privacy_engine.html", f"{_PE}.get_epsilon")
        ),
        Api(
            "opacus.PrivacyEngine.save_checkpoint",
            url=doc("privacy_engine.html", f"{_PE}.save_checkpoint"),
        ),
        Api("opacus.PrivacyEngine.load_checkpoint", url=doc("privacy_engine.html")),
    ),
    docs=(
        "https://opacus.ai/api/privacy_engine.html",
        "https://opacus.ai/tutorials/",
        "https://opacus.ai/docs/faq",
        "https://arxiv.org/abs/1607.00133",
    ),
)

DELTA = 1e-5


# ---------------------------------------------------------------------------
# Shared by the Opacus topics
# ---------------------------------------------------------------------------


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
    x, y = data.moons(n_train, noise=0.15, seed=seed)
    x_val, y_val = data.moons(500, noise=0.15, seed=seed + 1000)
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


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------


@dataclass
class DPStep:
    """One optimizer step of private training."""

    step: int
    epoch: int
    loss: float
    batch_size: int  # varies from step to step under Poisson sampling
    val_accuracy: float
    epsilon: float  # spent so far, for DELTA


@demo("Train privately: accuracy and epsilon step by step", slow=True, fast={"epochs": 1})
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


def _train(
    noise_multiplier: float | None, epochs: int, seed: int, accountant: str = "prv"
) -> dict[str, Any]:
    """Final accuracy and epsilon of one run; noise_multiplier=None is plain SGD."""
    d = moon_splits(seed=seed)
    model = mlp(seed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5, momentum=0.5)
    train_loader = loader(d["x"], d["y"], 25, seed)
    engine = None
    if noise_multiplier is not None:
        engine = new_engine(accountant)
        with quiet():
            model, optimizer, train_loader = engine.make_private(
                module=model,
                optimizer=optimizer,
                data_loader=train_loader,
                noise_multiplier=noise_multiplier,
                max_grad_norm=1.0,
                noise_generator=torch.Generator().manual_seed(seed),
            )
    with one_thread(), quiet():
        for _ in range(epochs):
            for xb, yb in train_loader:
                optimizer.zero_grad()
                nn.functional.cross_entropy(model(xb), yb).backward()
                optimizer.step()
    if engine is None or noise_multiplier == 0:
        # Without noise there is no privacy guarantee at all: epsilon is infinite.
        epsilon = float("inf")
    else:
        with quiet():
            epsilon = float(engine.get_epsilon(DELTA))
    return {"model": model, "accuracy": accuracy(model, d["x_val"], d["y_val"]), "epsilon": epsilon}


@demo(
    "The privacy-utility trade-off",
    slow=True,
    fast={"noise_multipliers": (0.0, 2.0), "epochs": 2},
)
def privacy_utility(
    noise_multipliers: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0),
    epochs: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Validation accuracy and final epsilon for several noise multipliers.

    More noise buys a smaller epsilon (a stronger guarantee) and costs
    accuracy. Noise multiplier 0 still clips every per-example gradient, so
    the gap between it and plain SGD is the cost of clipping alone.
    """
    # Same data, model seed and batches for every run: only the noise differs.
    rows = [{"noise multiplier": "none (plain SGD)", **_without_model(_train(None, epochs, seed))}]
    for sigma in noise_multipliers:
        rows.append({"noise multiplier": sigma, **_without_model(_train(sigma, epochs, seed))})
    return {"rows": rows, "delta": DELTA, "epochs": epochs}


def _without_model(result: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in result.items() if k != "model"}


@demo("make_private_with_epsilon: pick the budget, get the noise", slow=True)
def with_target_epsilon(
    target_epsilon: float = 2.0, epochs: int = 4, batch_size: int = 25, seed: int = 0
) -> dict[str, Any]:
    """Ask for (epsilon, delta) after a number of epochs; Opacus solves for the noise.

    The noise multiplier is found by bisection over the accountant's epsilon
    for the planned number of steps (epochs x N / batch size at sample rate
    batch size / N). Training exactly that long then spends the budget.
    """
    d = moon_splits(seed=seed)
    model = mlp(seed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5, momentum=0.5)
    engine = new_engine()
    with quiet():
        model, optimizer, train_loader = engine.make_private_with_epsilon(
            module=model,
            optimizer=optimizer,
            data_loader=loader(d["x"], d["y"], batch_size, seed),
            target_epsilon=target_epsilon,
            target_delta=DELTA,
            epochs=epochs,
            max_grad_norm=1.0,
        )
    # Count the steps: the budget only holds if training stops at the plan.
    steps = 0
    with one_thread(), quiet():
        for _ in range(epochs):
            for xb, yb in train_loader:
                optimizer.zero_grad()
                nn.functional.cross_entropy(model(xb), yb).backward()
                optimizer.step()
                steps += 1
        with quiet():
            spent = float(engine.get_epsilon(DELTA))
    return {
        "target epsilon": target_epsilon,
        "noise multiplier chosen": optimizer.noise_multiplier,
        "sample rate": batch_size / len(d["x"]),
        "steps taken": steps,
        "planned steps": epochs * len(d["x"]) // batch_size,
        "epsilon spent": spent,
        "accountant": engine.accountant.mechanism(),
        "validation accuracy": accuracy(model, d["x_val"], d["y_val"]),
    }


@demo("Checkpoints: save and resume private training")
def checkpoint_roundtrip(steps: int = 20, seed: int = 0) -> dict[str, Any]:
    """save_checkpoint stores the model, the optimizer and the accountant together.

    The accountant's history (noise multiplier, sample rate, number of steps)
    is part of the privacy budget: resuming with a fresh accountant would
    silently restart epsilon at zero. load_checkpoint restores all three into
    freshly made-private objects.
    """
    d = moon_splits(seed=seed)

    def private(model_seed: int) -> tuple[Any, Any, Any, Any]:
        engine = new_engine(accountant="rdp")
        model = mlp(model_seed)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        with quiet():
            model, optimizer, train_loader = engine.make_private(
                module=model,
                optimizer=optimizer,
                data_loader=loader(d["x"], d["y"], 25, seed),
                noise_multiplier=1.0,
                max_grad_norm=1.0,
            )
        return engine, model, optimizer, train_loader

    engine, model, optimizer, train_loader = private(seed)
    with one_thread(), quiet():
        for i, (xb, yb) in enumerate(train_loader):
            if i == steps:
                break
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(xb), yb).backward()
            optimizer.step()
    with tempfile.TemporaryDirectory() as tmp, quiet():
        path = Path(tmp) / "private.pt"
        engine.save_checkpoint(
            path=path, module=model, optimizer=optimizer, checkpoint_dict={"note": "demo"}
        )
        size = path.stat().st_size
        # A different seed: the restored weights must come from the file.
        engine2, model2, optimizer2, _ = private(seed + 1)
        before = accuracy(model2, d["x_val"], d["y_val"])
        extra = engine2.load_checkpoint(path=path, module=model2, optimizer=optimizer2)
        epsilon, epsilon2 = float(engine.get_epsilon(DELTA)), float(engine2.get_epsilon(DELTA))
    same = all(
        torch.equal(a, b)
        for a, b in zip(model.state_dict().values(), model2.state_dict().values(), strict=True)
    )
    return {
        "checkpoint size (bytes)": size,
        # load_checkpoint returns the dict after taking out the optimizer state.
        "keys returned by load_checkpoint": sorted(extra),
        "weights restored": same,
        "accuracy before loading": before,
        "accuracy after loading": accuracy(model2, d["x_val"], d["y_val"]),
        # The history holds (noise multiplier, sample rate, steps) entries;
        # consecutive steps with the same settings share one entry.
        "accountant history saved": engine.accountant.history,
        "accountant history restored": engine2.accountant.history,
        "epsilon before saving": epsilon,
        "epsilon after loading": epsilon2,
    }
