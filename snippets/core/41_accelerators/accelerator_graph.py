"""torch.accelerator.Graph: capture once, replay many times

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


def accelerator_graph(size: int = 2000, replays: int = 3) -> dict[str, Any]:
    """Record a sequence of device operations and replay it without Python overhead.

    Replaying skips the per-operator launch cost, which dominates small, fast
    operators. The graph is static: same shapes, same memory addresses, no
    data-dependent control flow. Inputs are changed by writing into the captured
    tensors in place.
    """
    device = torch.accelerator.current_accelerator()
    x = torch.zeros(size, device=device)
    stream = torch.Stream(device)
    try:
        graph = torch.accelerator.Graph()
        # Everything executed in the block on this stream is recorded, and also
        # runs once.
        with stream, graph:
            x += 1
    except (RuntimeError, NotImplementedError) as err:
        raise Unavailable(
            f"The {device.type} backend has no graph capture: {str(err).splitlines()[0][:120]}",
            "Graphs are implemented for CUDA and XPU.",
        ) from err
    after_capture = x[0].item()
    for _ in range(replays):
        graph.replay()
    torch.accelerator.synchronize()
    return {
        "device": str(device),
        "x[0] after capture (the block ran once)": after_capture,
        f"x[0] after {replays} replays": x[0].item(),
        "expected": 1.0 + replays,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(accelerator_graph())
