"""core/29 · CNN training: filters and feature maps.

A convolutional network is easier to trust once you have looked inside one.
This topic trains a small CNN on tiny synthetic images (bars and squares, and
seven-segment digits) and then opens it up: the filters it learned, what each
layer computes for one image, where it confuses classes, which pixels its
decision depends on, and what the channels_last memory format and simple
augmentations change. Real MNIST is one toggle away.

Docs: https://docs.pytorch.org/docs/2.15/nn.html#convolution-layers
      https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook
      https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html
"""

from __future__ import annotations

import contextlib
import functools
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from torch_tour import data, training
from torch_tour.env import Unavailable, optional_import, pick_device
from torch_tour.registry import Api, Topic, demo

# Optional: only the MNIST demo needs it, and only when its download toggle is on.
torchvision = optional_import("torchvision")

TOPIC = Topic(
    id="core/29",
    title="CNN training: filters and feature maps",
    summary=(
        "A small CNN trained live on synthetic shape images, then inspected: first-layer "
        "filters before and after training, feature maps captured with forward hooks, a "
        "confusion matrix, input-gradient saliency, the channels_last memory format, simple "
        "tensor augmentations, and real MNIST behind an explicit download toggle."
    ),
    apis=(
        Api("torch.nn.Conv2d"),
        Api("torch.nn.MaxPool2d"),
        Api("torch.nn.AdaptiveAvgPool2d"),
        Api("torch.nn.ReLU"),
        Api("torch.nn.Flatten"),
        Api("torch.nn.CrossEntropyLoss"),
        Api("torch.nn.Module.register_forward_hook"),
        Api("torch.nn.Module.named_children"),
        Api("torch.nn.Module.requires_grad_"),
        Api("torch.nn.Module.to"),
        Api("torch.autograd.grad"),
        Api("torch.Tensor.requires_grad_"),
        Api("torch.channels_last"),
        Api("torch.Tensor.contiguous"),
        Api("torch.Tensor.is_contiguous"),
        Api("torch.Tensor.stride"),
        Api("torch.flip"),
        Api("torch.roll"),
        Api("torch.rot90"),
        Api("torch.bincount"),
        Api("torch.utils.tensorboard.writer.SummaryWriter.add_images"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/nn.html#convolution-layers",
        "https://docs.pytorch.org/docs/2.15/tensor_attributes.html#torch-memory-format",
        "https://docs.pytorch.org/docs/2.15/notes/autograd.html",
    ),
)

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
        make, n_train = data.shapes_images, 384
    elif dataset == "digits":
        make, n_train = data.segment_digits, 1024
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
    result = float(nn.functional.cross_entropy(logits, target)), training.accuracy(logits, target)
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
    run = training.fit(
        model,
        nn.CrossEntropyLoss(),
        torch.optim.Adam(model.parameters(), lr=lr),
        training.cycle(loader),
        steps=steps,
        metrics={"accuracy": training.accuracy},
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


@demo("Train a small CNN on shape images", slow=True, fast={"steps": 20})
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


@demo("First-layer filters before and after training")
def filters_before_after(
    dataset: str = "shapes", steps: int = 60, noise: float = 0.3
) -> dict[str, Any]:
    """The eight 5x5 kernels of the first convolution, at initialisation and after training.

    A first-layer filter is itself a tiny image: it responds most strongly to
    the patch that looks like it. Trained on bars and squares, several of the
    random kernels turn into horizontal or vertical stripe and edge detectors;
    for those the row/column ratio below is far from 1.
    """
    t = trained(steps, noise, dataset=dataset)
    before = t["initial"]["conv1.weight"]
    after = t["model"].conv1.weight.detach()
    # How "oriented" a filter is: variation across its rows versus across its
    # columns. A horizontal-edge detector changes from row to row but little
    # along a row, so its ratio is large; a vertical one has a small ratio.
    across_rows = after.mean(dim=3).std(dim=2).flatten()
    across_columns = after.mean(dim=2).std(dim=2).flatten()
    return {
        "before": before,
        "after": after,
        "change": after - before,
        "variation across rows / across columns": (across_rows / across_columns).tolist(),
        "validation accuracy": t["val_accuracy"],
        "weight shape (out_channels, in_channels, height, width)": tuple(after.shape),
    }


@demo("Feature maps of every layer, captured with forward hooks")
def feature_maps(
    dataset: str = "shapes", index: int = 0, steps: int = 60, noise: float = 0.3
) -> dict[str, Any]:
    """Run one image through the network and keep what every layer produced.

    A forward hook is a function that PyTorch calls with a module's input and
    output each time the module runs. It lets you look inside a model without
    editing its `forward`.
    """
    t = trained(steps, noise, dataset=dataset)
    model: SmallCNN = t["model"]
    names = t["classes"]
    image = t["x_val"][index : index + 1]
    captured: dict[str, torch.Tensor] = {}

    def keep(name: str) -> Callable[[nn.Module, tuple, torch.Tensor], None]:
        def hook(module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
            # detach(): the picture should not hold on to the autograd graph.
            # Returning None leaves the output as it is; a returned tensor
            # would replace it for the rest of the forward pass.
            captured[name] = output.detach()[0]

        return hook

    handles = [module.register_forward_hook(keep(name)) for name, module in model.named_children()]
    try:
        with torch.no_grad():
            logits = model(image)
    finally:
        # Hooks stay attached until removed. A forgotten hook keeps running
        # (and keeps tensors alive) on every later forward pass.
        for handle in handles:
            handle.remove()
    return {
        "image": image[0],
        "true class": names[int(t["y_val"][index])],
        "predicted class": names[int(logits.argmax())],
        "probabilities": dict(zip(names, logits.softmax(dim=1)[0].tolist(), strict=True)),
        "maps": captured,
        "shapes": {name: tuple(value.shape) for name, value in captured.items()},
        # _forward_hooks is private; it is read here only to show that
        # handle.remove() really detached every hook.
        "hooks left on the model": sum(len(m._forward_hooks) for m in model.modules()),
    }


@demo("Confusion matrix", slow=True, fast={"steps": 20})
def confusion(
    dataset: str = "digits", steps: int = 80, noise: float = 0.2, test_noise: float = 0.2
) -> dict[str, Any]:
    """Which classes the network mixes up, on images it was not trained on.

    Accuracy is one number; the confusion matrix says where the errors are.
    Row = true class, column = predicted class, so everything off the diagonal
    is a mistake. The default stops training early on purpose, while the
    network still confuses classes.
    """
    t = trained(steps, noise, dataset=dataset)
    names = t["classes"]
    make = data.segment_digits if dataset == "digits" else data.shapes_images
    # A third seed: images neither training nor validation has seen.
    x, y = make(500, noise=test_noise, seed=4321)
    with torch.no_grad():
        predicted = t["model"](x).argmax(dim=1)
    classes = len(names)
    # Encode each (true, predicted) pair as one integer and count them.
    matrix = torch.bincount(y * classes + predicted, minlength=classes * classes)
    matrix = matrix.reshape(classes, classes)
    off_diagonal = matrix - torch.diag(matrix.diag())
    worst = int(off_diagonal.argmax())
    return {
        "matrix": matrix,
        "labels": list(names),
        "accuracy": float(matrix.diag().sum() / matrix.sum()),
        "most frequent mistake (true -> predicted)": (
            f"{names[worst // classes]} -> {names[worst % classes]}"
            f" ({int(off_diagonal.max())} times)"
        ),
        # Recall: of the images of a class, the fraction that was recognised.
        "recall per class": dict(
            zip(names, (matrix.diag() / matrix.sum(dim=1).clamp(min=1)).tolist(), strict=True)
        ),
        # Precision: of the images given a label, the fraction that deserved it.
        "precision per class": dict(
            zip(names, (matrix.diag() / matrix.sum(dim=0).clamp(min=1)).tolist(), strict=True)
        ),
    }


@demo("The channels_last memory format")
def channels_last(batch: int = 16, size: int = 64, repeats: int = 3) -> dict[str, Any]:
    """Store images as N-H-W-C in memory while the shape stays N-C-H-W.

    Only the order of the numbers in memory changes (the strides), not the
    shape and not the results. Convolution kernels on many backends (cuDNN with
    mixed precision, oneDNN on CPU) are faster in this layout. Whether it pays
    off depends on hardware and model, so the timing is reported, not promised.
    """
    g = torch.Generator().manual_seed(0)
    device = pick_device()
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU()
    ).to(device)
    x = torch.randn(batch, 3, size, size, generator=g).to(device)

    def timed(module: nn.Module, inputs: torch.Tensor) -> tuple[torch.Tensor, float]:
        with torch.no_grad():
            module(inputs)  # warm-up: the first call pays one-time setup costs
            start = time.perf_counter()
            for _ in range(repeats):
                out = module(inputs)
            if device.type != "cpu":
                torch.accelerator.synchronize()
        return out, (time.perf_counter() - start) / repeats

    reference, seconds_nchw = timed(model, x)

    # Module.to(memory_format=...) converts the 4-D weights; the input is
    # converted separately. A conv chooses its output layout from both: here
    # on CPU either one being channels_last already gives channels_last
    # output, but converting both is the documented recipe and keeps every
    # layer in one layout, without conversions in between.
    model_cl = model.to(memory_format=torch.channels_last)
    x_cl = x.to(memory_format=torch.channels_last)
    out_cl, seconds_nhwc = timed(model_cl, x_cl)
    return {
        "shape, contiguous (NCHW)": tuple(x.shape),
        "shape, channels_last": tuple(x_cl.shape),
        "strides, contiguous (NCHW)": x.stride(),
        "strides, channels_last": x_cl.stride(),
        "x_cl.is_contiguous()": x_cl.is_contiguous(),
        "x_cl.is_contiguous(memory_format=torch.channels_last)": x_cl.is_contiguous(
            memory_format=torch.channels_last
        ),
        "same values at the same index": bool(torch.equal(x, x_cl)),
        "conv weight is channels_last": model_cl[0].weight.is_contiguous(
            memory_format=torch.channels_last
        ),
        "output stays channels_last": out_cl.is_contiguous(memory_format=torch.channels_last),
        "outputs equal (allclose)": bool(torch.allclose(reference, out_cl, atol=1e-5)),
        "max |difference|": float((reference - out_cl).abs().max()),
        # .contiguous() goes back to the default layout.
        "x_cl.contiguous().stride()": x_cl.contiguous().stride(),
        "seconds per forward, NCHW (reported only)": seconds_nchw,
        "seconds per forward, channels_last (reported only)": seconds_nhwc,
        "device": str(device),
    }


@demo("Augmentation with plain tensor operations")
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


@demo("Saliency: which pixels the decision depends on")
def saliency(
    dataset: str = "shapes", index: int = 0, steps: int = 60, noise: float = 0.3
) -> dict[str, Any]:
    """The gradient of the winning class score with respect to the input image.

    Training differentiates the loss with respect to the weights. The same
    machinery can differentiate a score with respect to the pixels: a large
    absolute gradient marks a pixel whose change would move the decision most.
    """
    t = trained(steps, noise, dataset=dataset)
    model: SmallCNN = t["model"]
    names = t["classes"]
    # A fresh leaf tensor that tracks gradients; the dataset itself stays untouched.
    image = t["x_val"][index : index + 1].clone().requires_grad_(True)
    logits = model(image)
    winner = int(logits.argmax())
    # autograd.grad returns the gradient instead of accumulating it into .grad.
    # The model's weights are frozen, so the input is the only thing that is
    # differentiated.
    (gradient,) = torch.autograd.grad(logits[0, winner], image)
    return {
        "image": image.detach()[0, 0],
        "gradient": gradient[0, 0],
        "saliency": gradient[0, 0].abs(),
        # Gradient times input: where the image is non-zero and it mattered.
        "gradient x input": (gradient * image.detach())[0, 0],
        "predicted class": names[winner],
        "true class": names[int(t["y_val"][index])],
        "model parameters got gradients": any(p.grad is not None for p in model.parameters()),
    }


def data_root() -> Path:
    """Where downloaded datasets are kept (override with TORCH_TOUR_DATA)."""
    return Path(os.environ.get("TORCH_TOUR_DATA", "data")).resolve()


@demo(
    "Real data: MNIST behind a download toggle",
    slow=True,
    requires=("lib:torchvision",),
    fast={"steps": 20},
)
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
