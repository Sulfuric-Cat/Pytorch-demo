"""Checkpoint and resume: the same result as an uninterrupted run

From torch-tour core/28, Training loop, live curves and TensorBoard. Runs on its own; needs torch.

Generated from src/torch_tour/core/t28_training_loop.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import functools
import math
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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


def cycle(batches: Iterable[Batch]) -> Iterator[Batch]:
    """Repeat a finite iterable of batches forever (re-iterating it each epoch,
    so a DataLoader reshuffles)."""
    while True:
        yield from batches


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


def accuracy(logits: torch.Tensor, target: torch.Tensor) -> float:
    """Fraction of correct class predictions."""
    return float((logits.argmax(dim=-1) == target).float().mean())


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


def _one_thread_per_step(fn: Callable[..., Iterator[Any]]) -> Callable[..., Iterator[Any]]:
    """Make a training generator compute each step inside `_one_thread`.

    The count is restored before every `yield`, so the code that consumes the
    records (plotting, other notebook cells) never sees the changed setting,
    even if it stops iterating half-way.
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


@dataclass
class Problem:
    """A 2-D classification task, split into train and validation, plus a plot grid."""

    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    classes: int
    # Axes of the grid on which a decision boundary is evaluated.
    grid_x: torch.Tensor
    grid_y: torch.Tensor

    @property
    def grid(self) -> torch.Tensor:
        """All grid points as rows, ordered so that reshape(len(grid_y), len(grid_x)) works."""
        gx, gy = torch.meshgrid(self.grid_x, self.grid_y, indexing="xy")
        return torch.stack([gx.flatten(), gy.flatten()], dim=1)


def make_problem(
    dataset: str = "moons",
    n: int = 400,
    noise: float = 0.2,
    val_fraction: float = 0.25,
    seed: int = 0,
    resolution: int = 60,
) -> Problem:
    """Build one of the synthetic datasets and hold part of it back for validation."""
    if dataset == "moons":
        x, y = moons(n, noise=noise, seed=seed)
    elif dataset == "spirals":
        x, y = spirals(n, noise=noise, seed=seed)
    elif dataset == "blobs":
        x, y = blobs(n, spread=0.4 + 2 * noise, seed=seed)
    else:
        raise ValueError(f"unknown dataset {dataset!r}; choose moons, spirals or blobs")
    # The generators return the classes one after the other, so the split has
    # to be random: cutting off the tail would remove one class from training.
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    n_val = max(int(len(x) * val_fraction), 1)
    val, train = order[:n_val], order[n_val:]
    lo, hi = x.min(dim=0).values - 0.5, x.max(dim=0).values + 0.5
    return Problem(
        x_train=x[train],
        y_train=y[train],
        x_val=x[val],
        y_val=y[val],
        classes=int(y.max()) + 1,
        grid_x=torch.linspace(float(lo[0]), float(hi[0]), resolution),
        grid_y=torch.linspace(float(lo[1]), float(hi[1]), resolution),
    )


def make_mlp(width: int = 32, depth: int = 2, classes: int = 2, seed: int = 0) -> nn.Sequential:
    """`depth` hidden layers of `width` units; the seed fixes the initial weights."""
    torch.manual_seed(seed)
    layers: list[nn.Module] = []
    features = 2
    for _ in range(depth):
        layers += [nn.Linear(features, width), nn.Tanh()]
        features = width
    return nn.Sequential(*layers, nn.Linear(features, classes))


@dataclass
class TrainRecord:
    """Everything worth plotting about one optimizer step."""

    step: int
    loss: float  # training loss of this step's batch
    lr: float
    grad_norm: float  # global gradient norm before clipping
    accuracy: float  # training accuracy on this step's batch
    val_loss: float
    val_accuracy: float
    layer_grad_norms: dict[str, float] = field(default_factory=dict)
    # Predicted class at every grid point, shape (len(grid_y), len(grid_x)).
    # Only filled every few steps: it is the expensive part of a record.
    boundary: torch.Tensor | None = None


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[float, float]:
    """Loss and accuracy on held-out data, leaving the model in the mode it was in."""
    was_training = model.training
    # eval() switches Dropout off and makes BatchNorm use its running
    # statistics. This model has neither, but a loop that forgets the call
    # breaks silently the day such a layer is added.
    model.eval()
    device = next(model.parameters()).device
    logits = model(x.to(device))
    target = y.to(device)
    result = float(loss_fn(logits, target)), accuracy(logits, target)
    model.train(was_training)
    return result


@torch.no_grad()
def predict_grid(model: nn.Module, problem: Problem) -> torch.Tensor:
    """The class the model predicts at every grid point, for the boundary plot."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    predicted = model(problem.grid.to(device)).argmax(dim=1).cpu()
    model.train(was_training)
    return predicted.reshape(len(problem.grid_y), len(problem.grid_x))


@_one_thread_per_step
def loop_by_hand(
    dataset: str = "moons",
    steps: int = 200,
    batch_size: int = 32,
    lr: float = 0.05,
    clip: float = 1.0,
    noise: float = 0.2,
    seed: int = 0,
    writer: SummaryWriter | None = None,
) -> Iterator[TrainRecord]:
    """Every line a training loop needs, in the order it needs them.

    Nothing here is hidden in a helper: this is the loop that `training.fit`
    and every trainer library wrap.
    """
    problem = make_problem(dataset, noise=noise, seed=seed)
    device = pick_device()
    # The model must be on the device before the optimizer is created, because
    # the optimizer keeps references to the parameter tensors it is given.
    model = make_mlp(classes=problem.classes, seed=seed).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    epochs = -(-steps * batch_size // len(problem.x_train))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    loader = DataLoader(
        TensorDataset(problem.x_train, problem.y_train),
        batch_size=batch_size,
        # A new random order every epoch, drawn from a private generator so the
        # run is reproducible without touching the global seed.
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    step = 0
    for _epoch in range(epochs):
        # train() once per epoch: evaluation below may have switched to eval().
        model.train()
        for x, y in loader:
            # 1. Data to the device the model lives on.
            x, y = x.to(device), y.to(device)
            # 2. Clear old gradients. backward() adds to .grad, so without this
            #    every step would use the sum of all gradients so far.
            optimizer.zero_grad()
            # 3. Forward pass: predictions for this batch.
            logits = model(x)
            # 4. One number that says how wrong they are.
            loss = loss_fn(logits, y)
            # 5. Backward pass: fill .grad of every parameter.
            loss.backward()
            # 6. Clip: scale all gradients down when their joint norm exceeds
            #    `clip`. It returns the norm from before clipping, which is
            #    worth logging because spikes announce instability.
            grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), clip))
            # 7. Update the parameters from their gradients.
            used_lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            # 8. Advance the schedule, after the optimizer (core/27).
            scheduler.step()

            step += 1
            # 9. Evaluate on data the model has not trained on, without
            #    building a graph (no_grad inside `evaluate`).
            val_loss, val_accuracy = evaluate(model, loss_fn, problem.x_val, problem.y_val)
            record = TrainRecord(
                step=step,
                # float() copies the number out; keeping `loss` itself in a
                # list would keep every step's graph alive.
                loss=float(loss.detach()),
                lr=used_lr,
                grad_norm=grad_norm,
                accuracy=accuracy(logits.detach(), y),
                val_loss=val_loss,
                val_accuracy=val_accuracy,
            )
            if writer is not None:
                writer.add_scalars("loss", {"train": record.loss, "val": val_loss}, step)
                writer.add_scalar("lr", used_lr, step)
            yield record
            if step == steps:
                return


def _optimizer(name: str, parameters: Any, lr: float) -> torch.optim.Optimizer:
    if name == "sgd":
        return torch.optim.SGD(parameters, lr=lr)
    if name == "momentum":
        return torch.optim.SGD(parameters, lr=lr, momentum=0.9)
    if name == "adam":
        return torch.optim.Adam(parameters, lr=lr)
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=0.01)
    raise ValueError(f"unknown optimizer {name!r}; choose sgd, momentum, adam or adamw")


@_one_thread_per_step
def fit_mlp(
    dataset: str = "moons",
    width: int = 32,
    depth: int = 2,
    optimizer: str = "adam",
    lr: float = 0.01,
    steps: int = 300,
    batch_size: int = 64,
    noise: float = 0.2,
    seed: int = 0,
    boundary_every: int = 10,
    writer: SummaryWriter | None = None,
) -> Iterator[TrainRecord]:
    """The same loop through `training.fit`, with what the live view needs added per step.

    `fit` yields after every optimizer step, so this function can look at the
    model between steps: validation metrics every step, the decision boundary
    every `boundary_every` steps.
    """
    problem = make_problem(dataset, noise=noise, seed=seed)
    device = pick_device()
    model = make_mlp(width, depth, problem.classes, seed).to(device)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(problem.x_train, problem.y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    run = fit(
        model,
        loss_fn,
        _optimizer(optimizer, model.parameters(), lr),
        # cycle() restarts the loader when an epoch ends, which also reshuffles.
        cycle(loader),
        steps=steps,
        metrics={"accuracy": accuracy},
        writer=writer,
        device=device,
        # Per-layer gradient norms: the first thing to look at when a deep
        # model does not train (vanishing or exploding gradients).
        per_layer=True,
        histogram_every=50 if writer is not None else 0,
    )
    for step in run:
        val_loss, val_accuracy = evaluate(model, loss_fn, problem.x_val, problem.y_val)
        if writer is not None:
            writer.add_scalar("val/loss", val_loss, step.step)
            writer.add_scalar("val/accuracy", val_accuracy, step.step)
        show = step.step % boundary_every == 0 or step.step in (1, steps)
        yield TrainRecord(
            step=step.step,
            loss=step.loss,
            lr=step.lr,
            grad_norm=step.grad_norm,
            accuracy=step.metrics["accuracy"],
            val_loss=val_loss,
            val_accuracy=val_accuracy,
            layer_grad_norms=step.layer_grad_norms,
            boundary=predict_grid(model, problem) if show else None,
        )


@_one_thread_per_step
def overfitting(
    train_size: int = 40,
    noise: float = 0.35,
    width: int = 64,
    depth: int = 2,
    steps: int = 400,
    weight_decay: float = 0.0,
    seed: int = 0,
    writer: SummaryWriter | None = None,
) -> Iterator[TrainRecord]:
    """A big model on few, noisy points: the training loss keeps falling, validation does not.

    The model starts to memorise the noise in its few training points. From
    then on every step makes it better on those points and worse on new ones.
    The validation curve is the only place this shows, which is why data is
    held back at all. More data, a smaller model or weight decay all move the
    turning point.
    """
    # 400 validation points whatever the training size: a large held-out set
    # gives a smooth validation curve, so its turn is not mistaken for noise.
    problem = make_problem(
        "moons", n=train_size + 400, noise=noise, val_fraction=400 / (train_size + 400), seed=seed
    )
    model = make_mlp(width, depth, problem.classes, seed)
    loss_fn = nn.CrossEntropyLoss()
    # AdamW so that `weight_decay` is a real pull towards small weights (core/26).
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=weight_decay)
    run = fit(
        model,
        loss_fn,
        optimizer,
        # All training points in every step: no batch noise, so the only thing
        # left to explain a rising validation loss is memorisation.
        full_batch(problem.x_train, problem.y_train),
        steps=steps,
        metrics={"accuracy": accuracy},
        writer=writer,
    )
    for step in run:
        val_loss, val_accuracy = evaluate(model, loss_fn, problem.x_val, problem.y_val)
        if writer is not None:
            writer.add_scalar("val/loss", val_loss, step.step)
        show = step.step % 20 == 0 or step.step in (1, steps)
        yield TrainRecord(
            step=step.step,
            loss=step.loss,
            lr=step.lr,
            grad_norm=step.grad_norm,
            accuracy=step.metrics["accuracy"],
            val_loss=val_loss,
            val_accuracy=val_accuracy,
            boundary=predict_grid(model, problem) if show else None,
        )


def _train_epochs(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    loader: DataLoader,
    epochs: int,
) -> None:
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            optimizer.zero_grad()
            loss_fn(model(x), y).backward()
            optimizer.step()
        scheduler.step()


def checkpoint_resume(epochs: int = 6, stop_after: int = 3, seed: int = 0) -> dict[str, Any]:
    """Stop after some epochs, save, rebuild everything from the file, and finish.

    Four things carry the state of a run: the model's weights, the optimizer's
    buffers (momentum, Adam's moments), the scheduler's position, and every
    random number generator that training draws from (here the one that
    shuffles the batches). Leave any of them out and the resumed run drifts
    away from the uninterrupted one.
    """
    problem = make_problem("moons", n=256, seed=seed)

    def build() -> tuple[nn.Module, torch.optim.Optimizer, Any, torch.Generator, DataLoader]:
        model = make_mlp(16, 2, problem.classes, seed)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
        shuffle = torch.Generator().manual_seed(seed)
        loader = DataLoader(
            TensorDataset(problem.x_train, problem.y_train),
            batch_size=32,
            shuffle=True,
            generator=shuffle,
        )
        return model, optimizer, scheduler, shuffle, loader

    def weights(model: nn.Module) -> torch.Tensor:
        return torch.cat([p.detach().flatten() for p in model.parameters()])

    with _one_thread():
        model, optimizer, scheduler, shuffle, loader = build()
        _train_epochs(model, optimizer, scheduler, loader, epochs)
        reference = weights(model)

        model, optimizer, scheduler, shuffle, loader = build()
        _train_epochs(model, optimizer, scheduler, loader, stop_after)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pt"
            torch.save(
                {
                    "epoch": stop_after,
                    # state_dicts, not the objects: plain tensors and numbers
                    # load without the class definitions and across versions.
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "shuffle_generator": shuffle.get_state(),
                },
                path,
            )
            file_bytes = path.stat().st_size
            # torch.load defaults to weights_only=True: it only unpickles
            # tensors and plain containers, so a checkpoint cannot run code.
            checkpoint = torch.load(path)

        def resume(skip: tuple[str, ...] = ()) -> torch.Tensor:
            model, optimizer, scheduler, shuffle, loader = build()
            model.load_state_dict(checkpoint["model"])
            if "optimizer" not in skip:
                optimizer.load_state_dict(checkpoint["optimizer"])
            if "scheduler" not in skip:
                scheduler.load_state_dict(checkpoint["scheduler"])
            if "shuffle_generator" not in skip:
                shuffle.set_state(checkpoint["shuffle_generator"])
            _train_epochs(model, optimizer, scheduler, loader, epochs - checkpoint["epoch"])
            return weights(model)

        def distance(result: torch.Tensor) -> float:
            return float((result - reference).abs().max())

        resumed = resume()
        return {
            "checkpoint keys": list(checkpoint),
            "checkpoint size in bytes": file_bytes,
            "resumed run equals the uninterrupted run": bool(torch.equal(resumed, reference)),
            "max weight difference: everything restored": distance(resumed),
            "max weight difference: optimizer state left out": distance(resume(("optimizer",))),
            "max weight difference: scheduler state left out": distance(resume(("scheduler",))),
            "max weight difference: shuffle generator left out": distance(
                resume(("shuffle_generator",))
            ),
        }


if __name__ == "__main__":
    from pprint import pprint

    pprint(checkpoint_resume())
