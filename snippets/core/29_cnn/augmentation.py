"""Augmentation with plain tensor operations

From torch-tour core/29, CNN training: filters and feature maps. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/core/t29_cnn.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import functools
import os
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter


def _generator(seed: int) -> torch.Generator:
    # A private Generator keeps the global RNG untouched, so calling a data
    # helper never changes the random numbers of the demo that called it.
    return torch.Generator().manual_seed(seed)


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


# Which of the seven segments each digit lights, in the order
# top, top-right, bottom-right, bottom, bottom-left, top-left, middle.
_SEGMENTS = (
    (1, 1, 1, 1, 1, 1, 0),
    (0, 1, 1, 0, 0, 0, 0),
    (1, 1, 0, 1, 1, 0, 1),
    (1, 1, 1, 1, 0, 0, 1),
    (0, 1, 1, 0, 0, 1, 1),
    (1, 0, 1, 1, 0, 1, 1),
    (1, 0, 1, 1, 1, 1, 1),
    (1, 1, 1, 0, 0, 0, 0),
    (1, 1, 1, 1, 1, 1, 1),
    (1, 1, 1, 1, 0, 1, 1),
)


def segment_digits(
    n: int = 512, size: int = 16, noise: float = 0.2, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grayscale seven-segment digits 0 to 9, shape (n, 1, size, size), labels (n,).

    An offline stand-in for MNIST with ten classes. Each digit gets a random
    position, width and height, so a network has to recognise the arrangement
    of strokes rather than memorise pixels; some digits differ by one segment
    (8 and 0, 8 and 9, 7 and 1), which gives a confusion matrix something to show.
    """
    if size < 12:
        raise ValueError("size must be at least 12 to fit a digit")
    g = _generator(seed)
    images = torch.zeros(n, 1, size, size)
    labels = torch.randint(0, 10, (n,), generator=g)
    for i, label in enumerate(labels.tolist()):
        width = int(torch.randint(5, size // 2 + 1, (1,), generator=g))
        height = int(torch.randint(size // 2 + 2, size - 2, (1,), generator=g))
        top = int(torch.randint(1, size - height, (1,), generator=g))
        left = int(torch.randint(1, size - width, (1,), generator=g))
        bottom, right, middle = top + height - 1, left + width - 1, top + (height - 1) // 2
        top_on, tr, br, bottom_on, bl, tl, middle_on = _SEGMENTS[label]
        canvas = images[i, 0]
        if top_on:
            canvas[top, left : right + 1] = 1.0
        if middle_on:
            canvas[middle, left : right + 1] = 1.0
        if bottom_on:
            canvas[bottom, left : right + 1] = 1.0
        if tl:
            canvas[top : middle + 1, left] = 1.0
        if tr:
            canvas[top : middle + 1, right] = 1.0
        if bl:
            canvas[middle : bottom + 1, left] = 1.0
        if br:
            canvas[middle : bottom + 1, right] = 1.0
    images += noise * torch.randn(images.shape, generator=g)
    return images.clamp(0, 1), labels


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


CLASS_NAMES = ("horizontal bar", "vertical bar", "square")


# The two synthetic image sets and their class names, by label.
DATASETS: dict[str, tuple[str, ...]] = {
    "shapes": CLASS_NAMES,
    "digits": tuple(str(digit) for digit in range(10)),
}


@contextlib.contextmanager
def _one_thread() -> Iterator[None]:
    """Run the enclosed small-model code on a single thread.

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


class SmallCNN(nn.Module):
    """conv 5x5 -> ReLU -> max pool -> conv 3x3 -> ReLU -> average pool to 2x2 -> linear.

    Every stage is a module of its own (also the ReLUs), so a forward hook can
    be attached to each. The adaptive average pool always outputs 2x2 cells,
    whatever the image size, so the same class handles 16x16 shapes and 28x28
    MNIST digits.
    """

    def __init__(self, classes: int = 3, channels: int = 8) -> None:
        super().__init__()
        # padding = kernel_size // 2 keeps height and width unchanged.
        self.conv1 = nn.Conv2d(1, channels, kernel_size=5, padding=2)
        self.relu1 = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(channels, 2 * channels, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        # 2x2 rather than the common global average (1x1): a global average
        # keeps which features occur but not where, and a 7 and a 1 differ
        # mostly in where their strokes are. In a quick test on the digits,
        # 1x1 pooling reached about half the accuracy of 2x2 after 100 steps.
        self.avgpool = nn.AdaptiveAvgPool2d(2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(2 * channels * 2 * 2, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu1(self.conv1(x)))
        x = self.relu2(self.conv2(x))
        return self.fc(self.flatten(self.avgpool(x)))


def make_data(dataset: str = "shapes", noise: float = 0.3, seed: int = 0) -> dict[str, Any]:
    """Training and validation images of one synthetic set, plus its class names.

    shapes: 384 + 128 images of 3 classes. digits: 1024 + 256 images of 10
    classes, which need more examples per class to learn.
    """
    if dataset == "shapes":
        make, n_train = shapes_images, 384
    elif dataset == "digits":
        make, n_train = segment_digits, 1024
    else:
        raise ValueError(f"unknown dataset {dataset!r}; choose {' or '.join(DATASETS)}")
    x_train, y_train = make(n_train, noise=noise, seed=seed)
    # A different seed gives different images: a validation set, not a copy.
    x_val, y_val = make(n_train // 4, noise=noise, seed=seed + 1000)
    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
        "classes": DATASETS[dataset],
    }


@dataclass
class CnnStep:
    """One optimizer step of the CNN."""

    step: int
    loss: float
    lr: float
    accuracy: float  # on this step's training batch
    val_loss: float
    val_accuracy: float
    # First-layer weights, shape (channels, 1, 5, 5), on the first step, every
    # `filters_every` steps and on the last step.
    filters: torch.Tensor | None = None


@torch.no_grad()
def _validate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    logits = model(x.to(device))
    target = y.to(device)
    result = float(nn.functional.cross_entropy(logits, target)), accuracy(logits, target)
    model.train(was_training)
    return result


def _train(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    steps: int,
    lr: float,
    batch_size: int,
    seed: int,
    filters_every: int,
    writer: SummaryWriter | None,
) -> Iterator[CnnStep]:
    """The loop shared by the shapes demo and the MNIST demo."""
    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    run = fit(
        model,
        nn.CrossEntropyLoss(),
        torch.optim.Adam(model.parameters(), lr=lr),
        cycle(loader),
        steps=steps,
        metrics={"accuracy": accuracy},
        writer=writer,
    )
    for step in run:
        val_loss, val_accuracy = _validate(model, x_val, y_val)
        keep = step.step % filters_every == 0 or step.step in (1, steps)
        if writer is not None:
            writer.add_scalar("val/loss", val_loss, step.step)
            writer.add_scalar("val/accuracy", val_accuracy, step.step)
            if keep:
                # Filters as images: rescaled to 0..1, because add_images
                # expects intensities and weights are signed.
                kernels = model.conv1.weight.detach().cpu()
                spread = kernels.amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
                writer.add_images("filters/conv1", (kernels / spread + 1) / 2, step.step)
        yield CnnStep(
            step=step.step,
            loss=step.loss,
            lr=step.lr,
            accuracy=step.metrics["accuracy"],
            val_loss=val_loss,
            val_accuracy=val_accuracy,
            filters=model.conv1.weight.detach().cpu().clone() if keep else None,
        )


@_one_thread_per_step
def train_cnn(
    dataset: str = "shapes",
    steps: int = 100,
    lr: float = 0.01,
    channels: int = 8,
    batch_size: int = 64,
    noise: float = 0.3,
    seed: int = 0,
    filters_every: int = 10,
    writer: SummaryWriter | None = None,
) -> Iterator[CnnStep]:
    """Train `SmallCNN` on bars and squares (3 classes) or on digits (10 classes).

    Each record also carries the first-layer filters now and then, so the live
    view can show them turning from noise into stroke and edge detectors.
    """
    d = make_data(dataset, noise, seed)
    device = pick_device()
    # The seed fixes the initial weights, so "before training" is reproducible.
    torch.manual_seed(seed)
    model = SmallCNN(classes=len(d["classes"]), channels=channels).to(device)
    yield from _train(
        model,
        d["x_train"],
        d["y_train"],
        d["x_val"],
        d["y_val"],
        steps=steps,
        lr=lr,
        batch_size=batch_size,
        seed=seed,
        filters_every=filters_every,
        writer=writer,
    )


@functools.lru_cache(maxsize=4)
def trained(
    steps: int = 60, noise: float = 0.3, seed: int = 0, dataset: str = "shapes"
) -> dict[str, Any]:
    """A CNN trained for `steps` steps, plus its untrained twin and the data.

    The inspection demos below all need a trained network. Training takes a
    fraction of a second, but doing it once and sharing the result keeps every
    slider responsive. The cached model is shared, so the demos only read it.
    """
    d = make_data(dataset, noise, seed)
    torch.manual_seed(seed)
    model = SmallCNN(classes=len(d["classes"]))
    initial = {name: value.clone() for name, value in model.state_dict().items()}
    with _one_thread():
        history = list(
            _train(
                model,
                d["x_train"],
                d["y_train"],
                d["x_val"],
                d["y_val"],
                steps=steps,
                lr=0.01,
                batch_size=64,
                seed=seed,
                filters_every=max(steps, 1),
                writer=None,
            )
        )
    # Freeze the shared model: eval mode, no leftover gradients, and no
    # gradient tracking, so no demo can change it by accident.
    model.eval()
    model.zero_grad()
    model.requires_grad_(False)
    _, val_accuracy = _validate(model, d["x_val"], d["y_val"])
    return {
        "model": model,
        "initial": initial,
        "history": history,
        "val_accuracy": val_accuracy,
        **d,
    }


def augmentation(steps: int = 60, noise: float = 0.3, seed: int = 0) -> dict[str, Any]:
    """What a few simple augmentations do to the images, and to the network's accuracy.

    Augmentation shows the model altered copies of its training images so that
    it learns to ignore the alteration. The alteration must not change the
    label, and that depends on the task: rotating by 90 degrees is harmless for
    photos of cats but turns a horizontal bar into a vertical one.
    """
    t = trained(steps, noise)
    x, y = t["x_val"], t["y_val"]
    g = torch.Generator().manual_seed(seed)

    def cutout(batch: torch.Tensor) -> torch.Tensor:
        out = batch.clone()
        rows = torch.randint(0, batch.shape[-2] - 5, (len(batch),), generator=g)
        cols = torch.randint(0, batch.shape[-1] - 5, (len(batch),), generator=g)
        for i, (r, c) in enumerate(zip(rows.tolist(), cols.tolist(), strict=True)):
            out[i, :, r : r + 5, c : c + 5] = 0.0
        return out

    operations: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
        "original": lambda b: b,
        # Mirror left-right. A bar stays the same kind of bar.
        "flip": lambda b: torch.flip(b, dims=(-1,)),
        # Shift by 3 pixels; roll wraps around, so what leaves on one side
        # comes back on the other.
        "roll": lambda b: torch.roll(b, shifts=(3, 3), dims=(-2, -1)),
        "noise": lambda b: (b + 0.3 * torch.randn(b.shape, generator=g)).clamp(0, 1),
        "dimmer": lambda b: b * 0.5,
        "cutout": cutout,
        # Quarter turn: horizontal bars become vertical ones.
        "rot90": lambda b: torch.rot90(b, k=1, dims=(-2, -1)),
    }
    # After a quarter turn the labels 0 and 1 trade places; squares stay squares.
    turned_labels = torch.tensor([1, 0, 2])[y]
    examples, rows = {}, []
    with torch.no_grad():
        for name, operation in operations.items():
            batch = operation(x)
            predicted = t["model"](batch).argmax(dim=1)
            examples[name] = batch[:6]
            row = {
                "operation": name,
                "accuracy with the original labels": float((predicted == y).float().mean()),
            }
            if name == "rot90":
                row["accuracy with the turned labels"] = float(
                    (predicted == turned_labels).float().mean()
                )
            rows.append(row)
    return {"examples": examples, "labels": [CLASS_NAMES[i] for i in y[:6]], "rows": rows}


def data_root() -> Path:
    """Where downloaded datasets are kept (override with TORCH_TOUR_DATA)."""
    return Path(os.environ.get("TORCH_TOUR_DATA", "data")).resolve()


@_one_thread_per_step
def mnist(
    download: bool = False,
    steps: int = 300,
    train_images: int = 6000,
    lr: float = 0.005,
    batch_size: int = 64,
    seed: int = 0,
    root: str | None = None,
    writer: SummaryWriter | None = None,
) -> Iterator[CnnStep]:
    """The same network and loop on handwritten digits.

    Nothing is downloaded unless `download=True` is passed: a study app should
    not fetch 12 MB behind the reader's back, and tests must run offline. The
    files are kept under `data/` and reused on later runs.
    """
    if not download:
        raise Unavailable(
            "MNIST is only loaded on request: this demo was called with download=False.",
            "Switch the download toggle on (about 12 MB, stored under the data/ folder).",
        )
    folder = Path(root) if root is not None else data_root()
    # torchvision is used for the download and file format only. The .data
    # tensor holds all images as uint8, so no per-item transform is needed.
    train = torchvision.datasets.MNIST(str(folder), train=True, download=True)
    test = torchvision.datasets.MNIST(str(folder), train=False, download=True)

    def prepare(images: torch.Tensor) -> torch.Tensor:
        # uint8 0..255 -> float 0..1 -> zero mean, unit variance, using the
        # mean and standard deviation of the MNIST training set.
        return (images.unsqueeze(1).float() / 255 - 0.1307) / 0.3081

    x_train, y_train = prepare(train.data[:train_images]), train.targets[:train_images]
    x_val, y_val = prepare(test.data[:1000]), test.targets[:1000]
    torch.manual_seed(seed)
    model = SmallCNN(classes=10, channels=16).to(pick_device())
    yield from _train(
        model,
        x_train,
        y_train,
        x_val,
        y_val,
        steps=steps,
        lr=lr,
        batch_size=batch_size,
        seed=seed,
        filters_every=25,
        writer=writer,
    )


if __name__ == "__main__":
    from pprint import pprint

    pprint(augmentation())
