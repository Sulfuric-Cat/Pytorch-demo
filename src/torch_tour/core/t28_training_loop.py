"""core/28 · Training loop, live curves and TensorBoard.

Every training script, however large, is the same ten lines: move a batch to
the device, clear the gradients, forward, loss, backward, clip, step, schedule,
and now and then evaluate. This topic writes that loop out by hand once,
explains each line, then uses the shared `training.fit` generator to watch a
small network learn, overfit, stop and resume, and finally logs everything
TensorBoard can display.

Docs: https://docs.pytorch.org/docs/2.15/tensorboard.html
      https://docs.pytorch.org/docs/2.15/notes/autograd.html#locally-disabling-gradient-computation
      https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html
"""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import tempfile
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from torch_tour import data, tb, training
from torch_tour.env import pick_device
from torch_tour.registry import Api, Topic, demo
from torch_tour.viz.common import line_chart

_WRITER = "torch.utils.tensorboard.writer.SummaryWriter"
_WRITER_METHODS = (
    "add_scalar",
    "add_scalars",
    "add_histogram",
    "add_image",
    "add_images",
    "add_figure",
    "add_video",
    "add_audio",
    "add_text",
    "add_graph",
    "add_embedding",
    "add_pr_curve",
    "add_custom_scalars",
    "add_mesh",
    "add_hparams",
    "flush",
    "close",
)

TOPIC = Topic(
    id="core/28",
    title="Training loop, live curves and TensorBoard",
    summary=(
        "The complete training loop written out by hand and explained line by line, then "
        "run through training.fit with live loss curves, a decision boundary that moves "
        "while the model learns, overfitting made visible, checkpoint and resume, and every "
        "SummaryWriter method of torch.utils.tensorboard."
    ),
    apis=(
        Api("torch.nn.Module.train"),
        Api("torch.nn.Module.eval"),
        Api("torch.no_grad"),
        Api("torch.inference_mode"),
        Api("torch.Tensor.backward"),
        Api("torch.nn.utils.clip_grad_norm_"),
        Api("torch.save"),
        Api("torch.load"),
        Api("torch.nn.Module.state_dict"),
        Api("torch.nn.Module.load_state_dict"),
        Api("torch.Generator.get_state"),
        Api("torch.Generator.set_state"),
        Api(_WRITER),
        *(Api(f"{_WRITER}.{name}") for name in _WRITER_METHODS),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/tensorboard.html",
        "https://docs.pytorch.org/docs/2.15/notes/serialization.html",
        "https://docs.pytorch.org/docs/2.15/notes/randomness.html",
    ),
)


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
        x, y = data.moons(n, noise=noise, seed=seed)
    elif dataset == "spirals":
        x, y = data.spirals(n, noise=noise, seed=seed)
    elif dataset == "blobs":
        x, y = data.blobs(n, spread=0.4 + 2 * noise, seed=seed)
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
    result = float(loss_fn(logits, target)), training.accuracy(logits, target)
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


@demo("The training loop, written out by hand", slow=True, fast={"steps": 30})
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
                accuracy=training.accuracy(logits.detach(), y),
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


@demo(
    "An MLP learning live, with training.fit",
    slow=True,
    fast={"steps": 30, "boundary_every": 15},
)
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
    run = training.fit(
        model,
        loss_fn,
        _optimizer(optimizer, model.parameters(), lr),
        # cycle() restarts the loader when an epoch ends, which also reshuffles.
        training.cycle(loader),
        steps=steps,
        metrics={"accuracy": training.accuracy},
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


@demo(
    "Overfitting: when the validation loss turns around",
    slow=True,
    fast={"steps": 40, "width": 32},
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
    run = training.fit(
        model,
        loss_fn,
        optimizer,
        # All training points in every step: no batch noise, so the only thing
        # left to explain a rising validation loss is memorisation.
        training.full_batch(problem.x_train, problem.y_train),
        steps=steps,
        metrics={"accuracy": training.accuracy},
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


def summarize(records: list[TrainRecord]) -> dict[str, Any]:
    """The numbers a reader checks first after a run."""
    best = min(records, key=lambda r: r.val_loss)
    last = records[-1]
    return {
        "steps": last.step,
        "final train loss": last.loss,
        "final validation loss": last.val_loss,
        "final validation accuracy": last.val_accuracy,
        "best validation loss": best.val_loss,
        "best validation loss at step": best.step,
        # A positive gap that keeps growing is the signature of overfitting.
        "validation loss - train loss at the end": last.val_loss - last.loss,
    }


@demo("train() and eval(), no_grad and inference_mode")
def eval_modes() -> dict[str, Any]:
    """Two independent switches that are easy to mix up.

    `model.train()` / `model.eval()` change how layers behave (Dropout,
    BatchNorm). `torch.no_grad()` / `torch.inference_mode()` change whether
    autograd records the computation. Evaluation needs both: eval() for
    correct numbers, no_grad for speed and memory.
    """
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Dropout(0.5))
    x = torch.randn(16, 4)
    out: dict[str, Any] = {}

    model.train()
    out["train(): two passes give the same output"] = bool(torch.equal(model(x), model(x)))
    out["train(): children are in training mode"] = all(m.training for m in model.modules())
    mean_before = model[1].running_mean.clone()
    model(x)
    # In train mode BatchNorm normalises with the batch's own statistics and
    # updates its running averages as a side effect of the forward pass.
    out["train(): forward changed BatchNorm.running_mean"] = not torch.equal(
        mean_before, model[1].running_mean
    )

    model.eval()  # the same as model.train(False)
    out["eval(): two passes give the same output"] = bool(torch.equal(model(x), model(x)))
    mean_before = model[1].running_mean.clone()
    model(x)
    out["eval(): forward changed BatchNorm.running_mean"] = not torch.equal(
        mean_before, model[1].running_mean
    )
    # eval() does not stop autograd: this output still carries a graph.
    out["eval() alone: output.requires_grad"] = model(x).requires_grad

    with torch.no_grad():
        y = model(x)
    out["no_grad: output.requires_grad"] = y.requires_grad
    out["no_grad: output.is_inference()"] = y.is_inference()

    with torch.inference_mode():
        z = model(x)
    out["inference_mode: output.requires_grad"] = z.requires_grad
    # Stricter than no_grad: the result is marked and can never enter a graph
    # later, which lets PyTorch skip version counters and view tracking.
    out["inference_mode: output.is_inference()"] = z.is_inference()
    scale = model[0].weight.sum()
    try:
        # d(scale * z)/d(scale) = z, so autograd has to keep z for the backward pass.
        (scale * z).sum().backward()
        out["inference tensor used in a later graph"] = "worked"
    except RuntimeError as err:
        out["inference tensor used in a later graph"] = str(err).split(".")[0]
    # A no_grad result is an ordinary tensor and may be used in a graph afterwards.
    (scale * y).sum().backward()
    out["no_grad tensor used in a later graph"] = "worked"
    # Both also work as decorators, as on `evaluate` in this module.
    out["grad mode restored afterwards"] = torch.is_grad_enabled()
    return out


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


@demo("Checkpoint and resume: the same result as an uninterrupted run")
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


def video_support() -> str:
    """Why `add_video` cannot run here, or an empty string when it can."""
    # SummaryWriter.add_video encodes the frames as a GIF with moviepy.editor.
    # Without it the method prints a message and logs nothing.
    if importlib.util.find_spec("moviepy") is None:
        return "add_video encodes a GIF with the moviepy package, which is not installed."
    if importlib.util.find_spec("moviepy.editor") is None:
        return "add_video needs moviepy.editor, which moviepy 2 no longer ships."
    return ""


def read_tags(log_dir: Path) -> dict[str, list[str]]:
    """What TensorBoard will find in one run directory, read back from its event files."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    # size_guidance 0 means "keep everything"; the default keeps a sample.
    accumulator = EventAccumulator(
        str(log_dir), size_guidance={"scalars": 0, "images": 0, "histograms": 0, "tensors": 0}
    )
    accumulator.Reload()
    tags = accumulator.Tags()
    found = {kind: sorted(names) for kind, names in tags.items() if isinstance(names, list)}
    found["graph"] = ["model graph"] if tags.get("graph") else []
    return {kind: names for kind, names in found.items() if names}


@demo("Every SummaryWriter method", slow=True)
def tensorboard_tour(run: str | None = None) -> dict[str, Any]:
    """Write one of everything TensorBoard can show, and report what landed on disk.

    The run goes to `runs/core-28/<run>` (a timestamp by default). Start the
    viewer with `uv run tensorboard --logdir runs`.
    """
    g = torch.Generator().manual_seed(0)
    writer = tb.make_writer(TOPIC.id, run=run)
    log_dir = Path(writer.log_dir)
    calls: list[dict[str, str]] = []
    skipped: dict[str, str] = {}

    def note(method: str, tag: str, tab: str) -> None:
        calls.append({"method": method, "tag": tag, "TensorBoard tab": tab})

    problem = make_problem("moons", n=200)
    model = make_mlp(16, 2, problem.classes)
    try:
        # --- numbers over time ---
        for step in range(1, 21):
            loss = 1.0 / step
            # One curve per tag; a "/" in the tag groups charts into sections.
            writer.add_scalar("loss/train", loss, global_step=step)
            # Several curves in one chart. Each curve becomes its own sub-run
            # folder, which is why extra event files appear on disk.
            writer.add_scalars("loss_comparison", {"train": loss, "val": loss + 0.1}, step)
            # The distribution of a tensor's values, here a weight matrix.
            writer.add_histogram("weights/first_layer", model[0].weight + 0.01 * step, step)
        note("add_scalar", "loss/train", "Scalars")
        note("add_scalars", "loss_comparison", "Scalars (runs loss_comparison_train / _val)")
        note("add_histogram", "weights/first_layer", "Histograms, Distributions")

        # --- pictures ---
        images, _labels = data.shapes_images(16, seed=0)
        writer.add_image("shapes/first", images[0], global_step=0)  # (C, H, W)
        writer.add_images("shapes/batch", images, global_step=0)  # (N, C, H, W)
        note("add_image", "shapes/first", "Images")
        note("add_images", "shapes/batch", "Images")
        # A matplotlib figure is rendered to an image. Built with Figure(), not
        # pyplot, so nothing is left in pyplot's global registry.
        figure = line_chart({"loss": [1.0 / s for s in range(1, 21)]}, title="a matplotlib figure")
        writer.add_figure("figures/loss", figure, global_step=0)
        note("add_figure", "figures/loss", "Images")

        # --- video and audio ---
        reason = video_support()
        if reason:
            skipped["add_video"] = reason
        else:
            video = data.moving_square_video(frames=12, size=32)
            # Shape (N, T, C, H, W); uint8 values are taken as 0..255.
            writer.add_video("video/square", video.unsqueeze(0), global_step=0, fps=8)
            note("add_video", "video/square", "Images")
        tone = data.sine_wave(440.0, seconds=0.5, sample_rate=8000)
        # Shape (1, samples), values in [-1, 1].
        writer.add_audio("audio/tone", tone, global_step=0, sample_rate=8000)
        note("add_audio", "audio/tone", "Audio")

        # --- text ---
        writer.add_text("notes", "Run notes in **markdown**: lr 0.01, seed 0.", global_step=0)
        note("add_text", "notes", "Text")

        # --- the model's structure ---
        with warnings.catch_warnings():
            # add_graph records the model with the TorchScript tracer, which is
            # deprecated and says so; the graph tab has no other source yet.
            warnings.simplefilter("ignore")
            writer.add_graph(model, problem.x_train[:4])
        note("add_graph", "(no tag)", "Graphs")

        # --- high-dimensional points, projected in the browser ---
        with torch.no_grad():
            features = model[:-1](problem.x_train[:100])
        writer.add_embedding(
            features,
            metadata=[f"class {int(label)}" for label in problem.y_train[:100]],
            tag="hidden_features",
            global_step=0,
        )
        note("add_embedding", "hidden_features", "Projector")

        # --- precision-recall curve of a binary classifier ---
        with torch.no_grad():
            probability = model(problem.x_val).softmax(dim=1)[:, 1]
        writer.add_pr_curve("pr/class_1", problem.y_val, probability, global_step=0)
        note("add_pr_curve", "pr/class_1", "PR Curves")

        # --- a custom dashboard that combines existing scalar tags ---
        writer.add_custom_scalars(
            {"Overview": {"losses": ["Multiline", ["loss/train", "loss_comparison"]]}}
        )
        note("add_custom_scalars", "(layout)", "Custom Scalars")

        # --- 3-D geometry: a tetrahedron ---
        vertices = torch.tensor([[[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]])
        faces = torch.tensor([[[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]])
        colors = torch.randint(0, 256, (1, 4, 3), generator=g)
        writer.add_mesh("mesh/tetrahedron", vertices, colors=colors, faces=faces, global_step=0)
        note("add_mesh", "mesh/tetrahedron", "Mesh")

        # --- hyperparameters and the metric they led to, for comparing runs ---
        writer.add_hparams(
            {"lr": 0.01, "optimizer": "adam", "width": 16},
            {"hparam/accuracy": 0.9, "hparam/loss": 0.05},
            run_name="hparams",
        )
        note("add_hparams", "hparam/accuracy, hparam/loss", "HParams (sub-run hparams)")

        # flush() forces buffered events to disk now (a live TensorBoard then
        # shows them); close() flushes and releases the files.
        writer.flush()
        note("flush", "", "")
    finally:
        writer.close()
    note("close", "", "")

    event_files = sorted(
        str(p.relative_to(log_dir)) for p in log_dir.rglob("events.out.tfevents.*")
    )
    sub_runs = sorted({str(Path(name).parent) for name in event_files} - {"."})
    return {
        "log_dir": str(log_dir),
        "event files": event_files,
        "other files": sorted(
            str(p.relative_to(log_dir))
            for p in log_dir.rglob("*")
            if p.is_file() and "tfevents" not in p.name
        ),
        "tags": read_tags(log_dir),
        "tags in sub-runs": {name: read_tags(log_dir / name) for name in sub_runs},
        "calls": calls,
        "skipped": skipped,
        "command": f"uv run tensorboard --logdir {tb.runs_root().name}",
    }
