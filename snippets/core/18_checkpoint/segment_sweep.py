"""Memory against compute: the segments of checkpoint_sequential

From torch-tour core/18, Gradient checkpointing. Runs on its own; needs torch.

Generated from src/torch_tour/core/t18_checkpoint.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import weakref
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint_sequential


def segment_sweep(
    segments: int = 4, depth: int = 16, width: int = 64, batch: int = 32
) -> dict[str, Any]:
    """Measure what a deep sequential model holds for backward, and what it reruns.

    Memory is measured without a GPU by tracking the storage of every layer
    output with a weak reference: an output that is still alive after the
    forward pass is being held for backward. Compute is counted by a wrapper
    around each layer. `segments=0` means no checkpointing.
    """

    class Ledger:
        def __init__(self) -> None:
            self.storages: list[tuple[weakref.ref, int]] = []
            self.executions = 0

        def record(self, out: torch.Tensor) -> None:
            # The storage, not the tensor object: autograd may keep the data
            # alive through a different tensor that shares it.
            storage = out.untyped_storage()
            self.storages.append((weakref.ref(storage), storage.nbytes()))

        def alive_bytes(self) -> int:
            return sum(size for ref, size in self.storages if ref() is not None)

    class Counted(nn.Module):
        def __init__(self, inner: nn.Module, ledger: Ledger) -> None:
            super().__init__()
            self.inner, self.ledger = inner, ledger

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            # Counted on entry: a recomputation may be cut short inside the
            # layer by early stop, and it still has to count as an execution.
            self.ledger.executions += 1
            out = self.inner(inp)
            self.ledger.record(out)
            return out

    def measure(n_segments: int) -> tuple[dict[str, Any], torch.Tensor]:
        # Same seed for every run: identical weights, so gradients can be compared.
        torch.manual_seed(0)
        ledger = Ledger()
        model = nn.Sequential(
            *[
                Counted(nn.Sequential(nn.Linear(width, width), nn.Tanh()), ledger)
                for _ in range(depth)
            ]
        )
        x = torch.randn(batch, width)
        if n_segments == 0:
            loss = model(x).sum()
        else:
            loss = checkpoint_sequential(model, n_segments, x, use_reentrant=False).sum()
        # Only `loss` is referenced now: whatever is alive, the graph holds.
        held = ledger.alive_bytes()
        forward_runs = ledger.executions
        loss.backward()
        row = {
            "segments": n_segments,
            "activations held": held // (batch * width * 4),
            "kilobytes held": held / 1024,
            "layer executions": ledger.executions,
            "of which recomputed": ledger.executions - forward_runs,
            "alive after backward": ledger.alive_bytes(),
        }
        return row, model[0].inner[0].weight.grad.clone()

    counts = sorted({s for s in (1, 2, 4, 8, 16, 32, depth, segments) if 1 <= s <= depth})
    threads = torch.get_num_threads()
    try:
        # Many tiny matrix products: spreading each over several threads costs
        # more in hand-over than it saves, above all on a busy machine.
        torch.set_num_threads(1)
        baseline, reference = measure(0)
        rows, same = [baseline], True
        for count in counts:
            row, gradient = measure(count)
            rows.append(row)
            same = same and torch.allclose(gradient, reference, atol=1e-6)
    finally:
        torch.set_num_threads(threads)
    chosen = next(r for r in rows if r["segments"] == min(max(segments, 0), depth))
    # checkpoint_sequential checkpoints every segment but the last. So one input
    # is held per checkpointed segment after the first (the model input is not
    # an activation), plus every activation of the last segment.
    size = depth // max(chosen["segments"], 1)
    last = depth - size * (max(chosen["segments"], 1) - 1)
    return {
        "rows": rows,
        "chosen": chosen,
        "expected held = (segments - 1) + layers in the last segment": (
            depth if chosen["segments"] == 0 else chosen["segments"] - 1 + last
        ),
        "gradients identical for every segment count": bool(same),
        "bytes per activation": batch * width * 4,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(segment_sweep())
