"""A checkpoint you can resume from

From torch-tour core/13, Serialization and interop. Runs on its own; needs torch.

Generated from src/torch_tour/core/t13_serialization.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import io
from typing import Any

import torch
from torch import nn


def _save_bytes(obj: Any) -> io.BytesIO:
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    buffer.seek(0)
    return buffer


class _Net(nn.Module):
    def __init__(self, batchnorm: bool = True) -> None:
        super().__init__()
        # BatchNorm adds running statistics (buffers) to the state. The
        # training demo leaves it out: on a busy CPU each tiny call is slow.
        norm = nn.BatchNorm1d(8) if batchnorm else nn.Identity()
        self.body = nn.Sequential(nn.Linear(3, 8), norm, nn.ReLU(), nn.Dropout(0.2))
        self.head = nn.Linear(8, 1)
        # A buffer is state that is not trained: it is saved in the state_dict.
        self.register_buffer("seen", torch.zeros((), dtype=torch.int64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen += x.shape[0]
        return self.head(self.body(x))


def _batches(seed: int, count: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(count):
        x = torch.randn(32, 3, generator=g)
        out.append((x, (x[:, :1] - x[:, 1:2] * x[:, 2:]).tanh()))
    return out


def _train(model: nn.Module, opt: torch.optim.Optimizer, batches: list) -> list[float]:
    losses = []
    for x, y in batches:
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def checkpoint_resume(
    steps_before: int = 30, steps_after: int = 30, seed: int = 0
) -> dict[str, Any]:
    """Train, save a checkpoint, keep training; then resume from the file and compare.

    Resuming reproduces the uninterrupted run exactly only if the checkpoint
    holds everything the next steps depend on: parameters and buffers, the
    optimizer's moment estimates and step counts, and the random state (the
    model uses dropout).
    """
    batches = _batches(seed, steps_before + steps_after)
    # fork_rng restores the global generator on exit: the demo seeds it and
    # later rewinds it with set_rng_state, and neither may leak out.
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = _Net(batchnorm=False)
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        first = _train(model, opt, batches[:steps_before])
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "step": steps_before,
            "rng": torch.get_rng_state(),
        }
        buffer = _save_bytes(checkpoint)
        uninterrupted = _train(model, opt, batches[steps_before:])

        # A new process would start here: fresh objects, state from the file.
        state = torch.load(buffer)
        resumed_model = _Net(batchnorm=False)
        resumed_opt = torch.optim.Adam(resumed_model.parameters(), lr=0.01)
        resumed_model.load_state_dict(state["model"])
        resumed_opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        resumed = _train(resumed_model, resumed_opt, batches[state["step"] :])

        # Without the optimizer state Adam restarts its moment estimates.
        fresh_model = _Net(batchnorm=False)
        fresh_model.load_state_dict(state["model"])
        torch.set_rng_state(state["rng"])
        restarted = _train(
            fresh_model, torch.optim.Adam(fresh_model.parameters(), lr=0.01), batches[steps_before:]
        )

    opt_state = state["optimizer"]
    first_param = opt_state["state"][0]
    return {
        "losses": {
            "uninterrupted": first + uninterrupted,
            "resumed from checkpoint": first + resumed,
            "resumed without optimizer state": first + restarted,
        },
        "facts": {
            "checkpoint keys": list(checkpoint),
            "checkpoint bytes": buffer.getbuffer().nbytes,
            "optimizer state_dict keys": list(opt_state),
            # Parameters are referred to by position, not by name.
            "optimizer state is keyed by": list(opt_state["state"])[:4],
            "per-parameter Adam state": list(first_param),
            "param_groups[0]['params']": opt_state["param_groups"][0]["params"],
            "resumed losses equal uninterrupted": resumed == uninterrupted,
            "final parameters equal": all(
                torch.equal(a, b)
                for a, b in zip(
                    model.state_dict().values(), resumed_model.state_dict().values(), strict=True
                )
            ),
            "buffer 'seen' after resume": int(resumed_model.seen),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(checkpoint_resume())
