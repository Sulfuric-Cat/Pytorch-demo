"""Memory over one training step

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def _mb(n_bytes: int) -> float:
    return round(n_bytes / 2**20, 3)


def training_step_memory(batch: int = 256, width: int = 1024) -> list[dict[str, Any]]:
    """Device memory after each phase of a training step.

    The forward pass grows memory (activations are kept for backward), backward
    adds the gradients and then frees the graph, and the peak is what decides
    whether a batch size fits.
    """
    acc = torch.accelerator
    device = acc.current_accelerator()
    acc.empty_cache()
    acc.reset_peak_memory_stats()
    base = acc.memory_allocated()
    rows = []

    def mark(phase: str) -> None:
        # Wait for the device first: memory of queued work is not booked yet.
        acc.synchronize()
        rows.append(
            {
                "phase": phase,
                "allocated MiB": _mb(acc.memory_allocated() - base),
                "peak MiB": _mb(acc.max_memory_allocated() - base),
                "reserved MiB": _mb(acc.memory_reserved()),
            }
        )

    model = nn.Sequential(
        nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 10)
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters())
    mark("model on device")
    x = torch.randn(batch, width, device=device)
    y = torch.randint(0, 10, (batch,), device=device)
    mark("batch on device")
    loss = nn.functional.cross_entropy(model(x), y)
    mark("after forward")
    loss.backward()
    mark("after backward")
    optimizer.step()
    mark("after optimizer.step")
    # set_to_none=True (the default) releases the gradient tensors.
    optimizer.zero_grad(set_to_none=True)
    del loss
    mark("after zero_grad")
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(training_step_memory())
