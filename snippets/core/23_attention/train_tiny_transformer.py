"""Train a tiny transformer on a synthetic task

From torch-tour core/23, Attention and transformers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t23_attention.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.tensorboard import SummaryWriter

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


@contextlib.contextmanager
def single_thread() -> Iterator[None]:
    """Run tiny training steps on one intra-op thread, then restore the setting.

    Splitting matrices of a few hundred elements over a thread pool costs more
    than it saves, and on a busy machine the pool can make each step much slower.
    """
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(saved)


def sinusoidal_table(length: int, d_model: int) -> torch.Tensor:
    """The fixed encoding of "Attention Is All You Need": sines and cosines of geometric
    frequencies, interleaved along the feature axis."""
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    freq = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * -(math.log(1e4) / d_model))
    table = torch.zeros(length, d_model)
    table[:, 0::2] = torch.sin(position * freq)
    table[:, 1::2] = torch.cos(position * freq)
    return table


_VOCAB = 10  # token 0 is reserved as the marker of the "marked" task


def task_batch(
    task: str, n: int, length: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inputs and per-position targets of a synthetic sequence task.

    "reverse": output position i must copy input position length-1-i, a purely
    positional lookup. "marked": one position holds the marker token 0, and every
    output must be the token right AFTER it, which needs two hops (find the
    marker, then look one step further), so one layer is not enough.
    """
    x = torch.randint(1, _VOCAB, (n, length), generator=generator)
    if task == "reverse":
        return x, x.flip(1)
    rows = torch.arange(n)
    where = torch.randint(0, length - 1, (n,), generator=generator)
    x[rows, where] = 0
    return x, x[rows, where + 1].unsqueeze(1).expand(n, length).clone()


class TinyTransformer(nn.Module):
    """Token embedding + positional information + TransformerEncoder + linear read-out."""

    def __init__(self, d_model: int, nhead: int, layers: int, length: int, positional: str) -> None:
        super().__init__()
        self.positional = positional
        self.tokens = nn.Embedding(_VOCAB, d_model)
        self.learned = nn.Embedding(length, d_model)
        self.register_buffer("table", sinusoidal_table(length, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, 2 * d_model, dropout=0.0, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )
        self.head = nn.Linear(d_model, _VOCAB)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tokens(x)
        positions = torch.arange(x.shape[1], device=x.device)
        if self.positional == "learned":
            h = h + self.learned(positions)
        elif self.positional == "sinusoidal":
            h = h + self.table[: x.shape[1]]
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(self.embed(x)))

    @torch.no_grad()
    def attention_maps(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-head attention weights of every layer for the first sequence of `x`.

        The encoder layers call their attention with need_weights=False (the
        weights are never materialized by the fused kernels), so each layer's
        attention module is called again here, on the same normalized input.
        """
        h = self.embed(x)
        maps = {}
        for i, layer in enumerate(self.encoder.layers):
            a = layer.norm1(h)
            _, w = layer.self_attn(a, a, a, need_weights=True, average_attn_weights=False)
            for head in range(w.shape[1]):
                maps[f"layer {i} head {head}"] = w[0, head].cpu()
            h = layer(h)
        return maps


def _sequence_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # cross_entropy wants the class axis second: flatten (batch, position) into one axis.
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))


def _batches(task: str, length: int, g: torch.Generator) -> Iterator[tuple[torch.Tensor, ...]]:
    # A fresh batch every step: the model cannot memorize, it must learn the rule.
    while True:
        yield task_batch(task, 128, length, g)


def train_tiny_transformer(
    task: str = "reverse",
    layers: int = 1,
    nhead: int = 2,
    d_model: int = 32,
    positional: str = "learned",
    length: int = 8,
    steps: int = 200,
    lr: float = 3e-3,
    seed: int = 0,
    device: str = "auto",
    writer: Any = None,
    result: dict[str, Any] | None = None,
) -> Iterator[Step]:
    """Fit an encoder-only transformer with `training.fit`, one record per step.

    Pass a dict as `result` to receive the attention maps before and after
    training, test accuracy and one worked example. Things to try: "reverse"
    with positional="none" cannot be learned (see the positional demo), and
    "marked" needs layers=2.
    """
    g = torch.Generator().manual_seed(seed)
    # The model's initial weights come from the global RNG.
    torch.manual_seed(seed)
    target_device = pick_device(device)
    model = TinyTransformer(d_model, nhead, layers, length, positional)
    probe, _ = task_batch(task, 1, length, torch.Generator().manual_seed(seed + 1))
    before = model.attention_maps(probe)
    model.to(target_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    with single_thread():
        yield from fit(
            model,
            _sequence_loss,
            optimizer,
            _batches(task, length, g),
            steps=steps,
            metrics={"accuracy": accuracy},
            writer=writer,
            device=target_device,
        )
        if result is not None:
            model.eval()
            x_test, y_test = task_batch(task, 512, length, g)
            with torch.no_grad():
                prediction = model(x_test.to(target_device)).argmax(-1).cpu()
            result.update(
                {
                    "before": before,
                    "after": model.attention_maps(probe.to(target_device)),
                    "tokens": [str(t) if t else "*" for t in probe[0].tolist()],
                    "example input": probe[0].tolist(),
                    "example prediction": model(probe.to(target_device))
                    .argmax(-1)[0]
                    .cpu()
                    .tolist(),
                    "test accuracy (per position)": float((prediction == y_test).float().mean()),
                    "test accuracy (whole sequence right)": float(
                        (prediction == y_test).all(dim=1).float().mean()
                    ),
                    "chance level": 1 / (_VOCAB - 1),
                }
            )


if __name__ == "__main__":
    from pprint import pprint

    # The demo is a generator: it yields as it goes. Print the last result.
    *_, result = train_tiny_transformer()
    pprint(result)
