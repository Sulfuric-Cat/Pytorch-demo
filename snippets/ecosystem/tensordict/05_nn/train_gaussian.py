"""A tiny training loop driven by tensordicts

From torch-tour tensordict/05, tensordict.nn modules and distributions. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t05_nn.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import tensordict
import tensordict.nn as tdn
import torch
from torch import nn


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


@dataclass
class FitStep(Step):
    """A training step, plus the predicted band on a grid every 25 steps (else None)."""

    band: dict[str, torch.Tensor] | None = None


def _regression_data(n: int, seed: int) -> Any:
    """y = sin(x) with noise that grows with |x|: a model must learn the mean and the spread."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, generator=g) * 6 - 3
    y = torch.sin(x) + _true_scale(x) * torch.randn(n, 1, generator=g)
    return tensordict.TensorDict(x=x, y=y, batch_size=[n])


def _true_scale(x: torch.Tensor) -> torch.Tensor:
    return 0.05 + 0.25 * x.abs()


def train_gaussian(
    steps: int = 400,
    n: int = 256,
    hidden: int = 32,
    lr: float = 1e-2,
    seed: int = 0,
    writer: Any = None,
) -> Iterator[FitStep]:
    """Fit a mean and a standard deviation by maximizing the likelihood of the data.

    The model is a ProbabilisticTensorDictSequential: the network writes
    loc and scale, and get_dist(td) gives a Normal whose log_prob of the
    target is the training signal. Batches are TensorDicts indexed by one
    random index tensor, so x and y always stay aligned. The metric "NLL of
    the true model" is the loss the true mean and noise would get on this
    data: a reference the training loss approaches.
    """
    data = _regression_data(n, seed)
    floor = float(
        -torch.distributions.Normal(torch.sin(data["x"]), _true_scale(data["x"]))
        .log_prob(data["y"])
        .mean()
    )
    torch.manual_seed(seed)
    Mod = tdn.TensorDictModule
    net = nn.Sequential(
        nn.Linear(1, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2)
    )
    model = tdn.ProbabilisticTensorDictSequential(
        Mod(net, in_keys=["x"], out_keys=["params"]),
        # biased_softplus_0.5_0.01: the scale starts near 0.5 and never drops
        # below 0.01, which keeps the log-likelihood finite early in training.
        Mod(
            tdn.NormalParamExtractor(scale_mapping="biased_softplus_0.5_0.01"),
            in_keys=["params"],
            out_keys=["loc", "scale"],
        ),
        tdn.ProbabilisticTensorDictModule(
            in_keys=["loc", "scale"],
            out_keys=["y_hat"],
            distribution_class=torch.distributions.Normal,
        ),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed + 1)
    grid = tensordict.TensorDict(x=torch.linspace(-3, 3, 100)[:, None], batch_size=[100])
    start = time.perf_counter()
    for step in range(1, steps + 1):
        batch = data[torch.randint(0, n, (64,), generator=g)]
        optimizer.zero_grad(set_to_none=True)
        # The negative log-likelihood penalises a wrong mean less where the
        # predicted scale is large, so the network learns where data is noisy.
        loss = -model.get_dist(batch).log_prob(batch["y"]).mean()
        loss.backward()
        norm = grad_norm(model.parameters())
        optimizer.step()
        band = None
        if step == steps or step % 25 == 0:
            # MEAN reads the distribution's mean instead of sampling.
            with torch.no_grad(), tdn.set_interaction_type("mean"):
                pred = model(grid.clone())
            band = {
                "x": grid["x"][:, 0],
                "loc": pred["loc"][:, 0],
                "scale": pred["scale"][:, 0],
                "data_x": data["x"][:, 0],
                "data_y": data["y"][:, 0],
                "true_scale": _true_scale(grid["x"][:, 0]),
            }
        record = FitStep(
            step=step,
            loss=float(loss.detach()),
            lr=lr,
            grad_norm=norm,
            seconds=time.perf_counter() - start,
            metrics={"NLL of the true model": floor},
            band=band,
        )
        if writer is not None:
            writer.add_scalar("train/nll", record.loss, step)
            writer.add_scalar("train/grad_norm", norm, step)
        yield record
    if writer is not None:
        writer.flush()


if __name__ == "__main__":
    from pprint import pprint

    # The demo is a generator: it yields as it goes. Print the last result.
    *_, result = train_gaussian()
    pprint(result)
