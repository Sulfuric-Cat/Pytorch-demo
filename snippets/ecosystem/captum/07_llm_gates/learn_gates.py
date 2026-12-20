"""Stochastic gates learn a sparse feature mask

From torch-tour captum/07, LLM attribution and stochastic gates. Runs on its own; needs captum, torch.

Generated from src/torch_tour/ecosystem/captum/t07_llm_gates.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass

import captum.module as gates_module
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter


@contextlib.contextmanager
def one_thread() -> Iterator[None]:
    """Run tiny-model code on a single thread, then restore the setting.

    For tensors this small the thread pool costs more than the arithmetic, and
    on a busy machine the hand-offs stall: 60 training steps of the CNN below
    took 0.4 s on one thread and 8 s on four while other processes were busy.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@dataclass
class GateStep:
    """One optimizer step of the gated regression."""

    step: int
    loss: float
    mse: float
    l0: float  # the gates' regularisation term (expected number of open gates, weighted)
    gate_values: torch.Tensor  # deterministic gate values, clamped to [0, 1]
    active_probs: torch.Tensor  # probability that each gate is open


INFORMATIVE = (1, 4, 7)


def learn_gates(
    gate_type: str = "BinaryConcrete",
    reg_weight: float = 0.02,
    steps: int = 300,
    grouped: bool = False,
    seed: int = 0,
    writer: SummaryWriter | None = None,
) -> Iterator[GateStep]:
    """Learn which of ten input features a linear regression needs.

    Only features 1, 4 and 7 influence the target. Each gate multiplies its
    feature by a random value in [0, 1] whose distribution is learned; the
    regularisation returned by the gates' forward is the expected number of
    open gates (an L0 penalty) times `reg_weight`. Gates of useless features
    close because closing them costs nothing. With `grouped=True` a `mask`
    ties features into pairs that share one gate.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(512, 10, generator=g)
    weights = torch.zeros(10)
    weights[list(INFORMATIVE)] = torch.tensor([2.0, -1.5, 1.0])
    y = x @ weights + 0.1 * torch.randn(512, generator=g)
    # Pairs (0,1), (2,3), ... share a gate: 5 gates for 10 features.
    mask = torch.arange(10) // 2 if grouped else None
    n_gates = 5 if grouped else 10
    torch.manual_seed(seed)
    if gate_type == "BinaryConcrete":
        gates = gates_module.BinaryConcreteStochasticGates(
            n_gates, mask=mask, reg_weight=reg_weight
        )
    elif gate_type == "Gaussian":
        gates = gates_module.GaussianStochasticGates(n_gates, mask=mask, reg_weight=reg_weight)
    else:
        raise ValueError(f"unknown gate type {gate_type!r}")
    linear = nn.Linear(10, 1)
    optimizer = torch.optim.Adam([*gates.parameters(), *linear.parameters()], lr=0.05)
    for step in range(1, steps + 1):
        with one_thread():
            optimizer.zero_grad()
            # In training mode the gates sample; forward returns the gated
            # input and the regularisation term to add to the loss.
            gated, reg = gates(x)
            mse = nn.functional.mse_loss(linear(gated).squeeze(-1), y)
            loss = mse + reg
            loss.backward()
            optimizer.step()
        record = GateStep(
            step=step,
            loss=loss.item(),
            mse=mse.item(),
            l0=reg.item(),
            gate_values=gates.get_gate_values().detach(),
            active_probs=gates.get_gate_active_probs().detach(),
        )
        if writer is not None:
            writer.add_scalar("train/loss", record.loss, step)
            writer.add_scalar("train/mse", record.mse, step)
            writer.add_scalar("train/l0", record.l0, step)
            writer.add_scalar("gates/open", float((record.gate_values > 0.5).sum()), step)
        yield record
    if writer is not None:
        writer.flush()


if __name__ == "__main__":
    from pprint import pprint

    # The demo is a generator: it yields as it goes. Print the last result.
    *_, result = learn_gates()
    pprint(result)
