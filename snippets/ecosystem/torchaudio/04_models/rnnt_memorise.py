"""RNN-T: train on one utterance, then beam search

From torch-tour torchaudio/04, Models, losses and alignment. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t04_models.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import torch
import torchaudio.functional as F
import torchaudio.models as M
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


_RNNT = {
    "input_dim": 40,
    "encoding_dim": 32,
    "num_symbols": 8,
    "segment_length": 4,
    "right_context_length": 1,
    "time_reduction_input_dim": 40,
    "time_reduction_stride": 2,
    "transformer_num_heads": 2,
    "transformer_ffn_dim": 32,
    "transformer_num_layers": 2,
    "transformer_dropout": 0.0,
    "transformer_activation": "relu",
    "transformer_left_context_length": 8,
    "transformer_max_memory_size": 0,
    "transformer_weight_init_scale_strategy": "depthwise",
    "transformer_tanh_on_mem": True,
    "symbol_embedding_dim": 16,
    "num_lstm_layers": 1,
    "lstm_layer_norm": True,
    "lstm_layer_norm_epsilon": 1e-5,
    "lstm_dropout": 0.0,
}


# RNNTBeamSearch assumes the blank is the LAST symbol (it splits the joiner
# output into [:-1] tokens and [-1] blank), whatever `blank` it is given; the
# pretrained bundles follow that convention too. Use the same index for the
# loss and the predictor's start symbol.
BLANK = _RNNT["num_symbols"] - 1


class _Transducer(nn.Module):
    """Wraps an RNNT so that `model(features)` returns joiner logits for one fixed transcript.

    training.fit calls model(x) and loss_fn(output, y); the RNNT also needs the
    transcript as input (the predictor is fed the previous tokens), so the
    wrapper keeps it as a buffer.
    """

    def __init__(self, rnnt: nn.Module, targets: torch.Tensor) -> None:
        super().__init__()
        self.rnnt = rnnt
        self.register_buffer("targets", targets)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        frames = torch.full((features.shape[0],), features.shape[1])
        # The predictor sees "blank, then the tokens so far", so its input is
        # the transcript with a blank in front: U + 1 positions for U tokens.
        history = nn.functional.pad(self.targets, (1, 0), value=BLANK)
        lengths = torch.full((features.shape[0],), history.shape[1])
        logits, _, _, _ = self.rnnt(features, frames, history, lengths)
        return logits


def _rnnt_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # logits: (batch, frames after time reduction, target length + 1, symbols).
    frames = torch.full((logits.shape[0],), logits.shape[1], dtype=torch.int32)
    lengths = torch.full((logits.shape[0],), targets.shape[1], dtype=torch.int32)
    return F.rnnt_loss(logits, targets.int(), frames, lengths, blank=BLANK)


def rnnt_memorise(
    steps: int = 60, lr: float = 0.01, seed: int = 0, writer: Any = None
) -> Iterator[Step]:
    """A tiny Emformer RNN-T learns to transcribe one random "utterance".

    The RNN-T loss sums over every alignment of the transcript to the
    frames, so no frame-level labels are needed. The metric decodes with
    RNNTBeamSearch every 20 steps: the transcript appears once the loss is
    low. The blank is the last symbol (7), as RNNTBeamSearch requires.
    """
    g = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        rnnt = M.emformer_rnnt_model(**_RNNT)
    features = torch.randn(1, 20, 40, generator=g)
    targets = torch.tensor([[3, 1, 4, 1, 5, 2, 6]])
    model = _Transducer(rnnt, targets)
    search = M.RNNTBeamSearch(rnnt, blank=BLANK)
    calls = {"n": 0, "last": 0.0}

    def decoded_correct(_logits: torch.Tensor, y: torch.Tensor) -> float:
        # Beam search is expensive: run it every 20 steps and repeat the last value in between.
        calls["n"] += 1
        if calls["n"] % 20 == 0 or calls["n"] == steps:
            was_training = rnnt.training
            rnnt.eval()
            with torch.no_grad():
                best = search(features[0], torch.tensor(features.shape[1]), beam_width=4)[0]
            rnnt.train(was_training)
            tokens = best[0][1:]  # a hypothesis starts with the blank it was seeded with
            calls["last"] = float(tokens == y[0].tolist())
        return calls["last"]

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    data = full_batch(features, targets)
    yield from fit(
        model,
        _rnnt_loss,
        optimizer,
        data,
        steps=steps,
        metrics={"beam search exact": decoded_correct},
        writer=writer,
    )


if __name__ == "__main__":
    from pprint import pprint

    # The demo is a generator: it yields as it goes. Print the last result.
    *_, result = rnnt_memorise()
    pprint(result)
