"""update_bn: batch-norm statistics of an averaged model

From torch-tour core/27, LR schedulers and weight averaging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t27_schedulers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import functools
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn
from torch.optim import lr_scheduler, swa_utils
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
class AveragingStep:
    """One optimizer step of the noisy run, with the three sets of weights."""

    step: int
    lr: float
    loss: float  # training loss on this mini-batch
    # Validation loss and accuracy of "raw", "SWA" and "EMA" after this step.
    # SWA is absent until averaging starts.
    val_loss: dict[str, float] = field(default_factory=dict)
    val_accuracy: dict[str, float] = field(default_factory=dict)
    # All parameters flattened to one vector, per set of weights.
    weights: dict[str, torch.Tensor] = field(default_factory=dict)


def _flat(module: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in module.parameters()])


@_one_thread_per_step
def swa_training(
    steps: int = 300,
    swa_start: int = 150,
    lr: float = 0.5,
    swa_lr: float = 0.2,
    ema_decay: float = 0.95,
    batch_size: int = 16,
    seed: int = 0,
    writer: SummaryWriter | None = None,
) -> Iterator[AveragingStep]:
    """Train with small batches and a large learning rate, and average the weights.

    Small batches make every step noisy, so the raw weights keep bouncing around
    a good region. Averaging cancels the bouncing: the SWA and EMA models have
    a steadier validation loss than the model they are averaged from, at the
    cost of one extra copy of the weights each.
    """
    x, y = moons(600, noise=0.3, seed=seed)
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(x), generator=g)
    train_x, train_y = x[order[:200]], y[order[:200]]
    val_x, val_y = x[order[200:]], y[order[200:]]

    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 2)
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    swa_model = swa_utils.AveragedModel(model)
    ema_model = swa_utils.AveragedModel(
        model, multi_avg_fn=swa_utils.get_ema_multi_avg_fn(ema_decay)
    )
    # Phase 1: an ordinary cosine decay. Phase 2: SWALR moves the lr to the
    # constant `swa_lr` and holds it there; SWA wants a steady, fairly high lr
    # so that the weights it averages explore the good region.
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(swa_start, 1), eta_min=swa_lr)
    swa_scheduler = swa_utils.SWALR(optimizer, swa_lr=swa_lr, anneal_epochs=10)

    for step in range(1, steps + 1):
        batch = torch.randint(0, len(train_x), (batch_size,), generator=g)
        optimizer.zero_grad()
        loss = loss_fn(model(train_x[batch]), train_y[batch])
        loss.backward()
        used_lr = optimizer.param_groups[0]["lr"]
        optimizer.step()

        # EMA follows the model from the first step; SWA only starts once the
        # model is in a good region, otherwise early bad weights spoil the mean.
        ema_model.update_parameters(model)
        if step > swa_start:
            swa_model.update_parameters(model)
            swa_scheduler.step()
        else:
            scheduler.step()

        evaluated = {"raw": model, "EMA": ema_model}
        if step > swa_start:
            evaluated["SWA"] = swa_model
        record = AveragingStep(step=step, lr=used_lr, loss=float(loss.detach()))
        with torch.no_grad():
            for name, module in evaluated.items():
                logits = module(val_x)
                record.val_loss[name] = float(loss_fn(logits, val_y))
                record.val_accuracy[name] = float((logits.argmax(1) == val_y).float().mean())
                record.weights[name] = _flat(module)
        if writer is not None:
            writer.add_scalar("train/loss", record.loss, step)
            writer.add_scalar("train/lr", record.lr, step)
            writer.add_scalars("val/loss", record.val_loss, step)
        yield record
    if writer is not None:
        writer.flush()


def update_bn_effect(steps: int = 80, lr: float = 0.5, seed: int = 0) -> dict[str, Any]:
    """Why an averaged model with BatchNorm needs one more pass over the data.

    BatchNorm's running mean and variance describe the activations produced by
    the weights they were collected with. The averaged model has other weights:
    by default its buffers are simply copied from the last model it was shown,
    so in eval mode it normalises with statistics that belong to a different
    network. `update_bn` recomputes them with one pass over the training data.
    """
    x, y = moons(400, noise=0.2, seed=seed)
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, 2))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    swa_model = swa_utils.AveragedModel(model)
    # The alternative: treat buffers like weights and average them as well.
    swa_with_buffers = swa_utils.AveragedModel(model, use_buffers=True)
    with _one_thread():
        for step in range(steps):
            # Small batches and a high lr: the last model is far from the average.
            batch = torch.randint(0, len(x), (32,), generator=g)
            optimizer.zero_grad()
            loss_fn(model(x[batch]), y[batch]).backward()
            optimizer.step()
            if step >= steps // 2:
                swa_model.update_parameters(model)
                swa_with_buffers.update_parameters(model)

    def evaluate(module: nn.Module) -> dict[str, float]:
        module.eval()
        with torch.no_grad():
            logits = module(x)
        return {
            "loss": float(loss_fn(logits, y)),
            "accuracy": float((logits.argmax(1) == y).float().mean()),
        }

    bn = swa_model.module[1]
    with torch.no_grad():
        # What the averaged first layer really feeds into its BatchNorm.
        activations = swa_model.module[0](x)
    true_mean, true_var = activations.mean(dim=0), activations.var(dim=0)

    def mismatch() -> dict[str, float]:
        return {
            "max |running_mean - true mean|": float((bn.running_mean - true_mean).abs().max()),
            "max |running_var - true variance|": float((bn.running_var - true_var).abs().max()),
        }

    out: dict[str, Any] = {
        "buffers equal the last model's (use_buffers=False)": bool(
            torch.equal(bn.running_mean, model[1].running_mean)
        ),
        "buffers equal the last model's (use_buffers=True)": bool(
            torch.equal(swa_with_buffers.module[1].running_mean, model[1].running_mean)
        ),
        "statistics before update_bn": mismatch(),
        "SWA model before update_bn": evaluate(swa_model),
    }
    # update_bn feeds the first element of each batch through the model in
    # train mode, so a loader of (input, target) pairs works as is. The whole
    # set goes in as one batch here: the data is sorted by class, and averaging
    # the variances of single-class batches would not give the overall variance.
    loader = DataLoader(TensorDataset(x, y), batch_size=len(x))
    swa_utils.update_bn(loader, swa_model)
    out["statistics after update_bn"] = mismatch()
    out["SWA model after update_bn"] = evaluate(swa_model)
    out["SWA model with use_buffers=True"] = evaluate(swa_with_buffers)
    out["last raw model"] = evaluate(model)
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(update_bn_effect())
