"""Saved tensors and their hooks

From torch-tour core/14, Autograd mechanics and the graph. Runs on its own; needs torch.

Generated from src/torch_tour/core/t14_autograd.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.autograd import graph as autograd_graph


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def _shape(t: torch.Tensor) -> str:
    return "x".join(map(str, t.shape)) or "scalar"


def saved_tensors(rows: int = 256, cols: int = 64, half: bool = True) -> dict[str, Any]:
    """Count what a graph saves for backward, and store it differently.

    `saved_tensors_hooks` intercepts every tensor a node saves: `pack` decides
    what is kept, `unpack` must return a tensor again when backward needs it.
    Here the saved activations are optionally kept in float16 to halve their
    size, at the price of a small gradient error.
    """
    g = torch.Generator().manual_seed(0)
    x = torch.randn(rows, cols, generator=g, requires_grad=True)

    def loss_fn() -> torch.Tensor:
        return (x.exp() * x.sin()).sum()

    (exact,) = torch.autograd.grad(loss_fn(), x)

    packed: list[tuple[str, int]] = []

    def pack(t: torch.Tensor) -> torch.Tensor:
        stored = t.to(torch.float16) if half else t
        packed.append((_shape(t), stored.nbytes))
        return stored

    def unpack(stored: torch.Tensor) -> torch.Tensor:
        # Backward formulas expect the original dtype back.
        return stored.to(torch.float32)

    # The hooks apply to graphs built inside the block; backward may run later.
    with autograd_graph.saved_tensors_hooks(pack, unpack):
        loss = loss_fn()
    (approx,) = torch.autograd.grad(loss, x)

    # save_on_cpu is the ready-made pair: pack moves to CPU memory, unpack moves
    # back to the original device. On a CPU-only machine it changes nothing.
    with autograd_graph.save_on_cpu(pin_memory=False):
        loss = loss_fn()
    (via_cpu,) = torch.autograd.grad(loss, x)

    # Code that relies on saved tensors staying untouched can forbid hooks.
    with autograd_graph.disable_saved_tensors_hooks("saved tensors hooks are disabled here"):
        refusal = _error(lambda: autograd_graph.saved_tensors_hooks(pack, unpack).__enter__())
    return {
        "tensors saved by the graph": len(packed),
        "their shapes": sorted({shape for shape, _ in packed}),
        "bytes held for backward": sum(n for _, n in packed),
        "bytes if kept as float32": len(packed) * x.nbytes,
        "max gradient error from packing": float((approx - exact).abs().max()),
        "max |gradient|": float(exact.abs().max()),
        "save_on_cpu gives the exact gradient": bool(torch.equal(via_cpu, exact)),
        "entering hooks where they are disabled": refusal,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(saved_tensors())
