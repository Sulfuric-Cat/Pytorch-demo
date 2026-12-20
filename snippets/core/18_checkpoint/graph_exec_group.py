"""Several backward calls: GraphExecGroup

From torch-tour core/18, Gradient checkpointing. Runs on its own; needs torch.

Generated from src/torch_tour/core/t18_checkpoint.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.utils.checkpoint import GraphExecGroup, checkpoint


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def graph_exec_group() -> dict[str, Any]:
    """Share one recomputation between backward calls.

    Every backward call that reaches a checkpointed region recomputes it. When
    several gradients are taken through the same region one after another (one
    per output, say), the calls can be grouped so the region is recomputed once.
    The calls must not need the same saved tensor.
    """
    x = torch.randn(3, generator=torch.Generator().manual_seed(0), requires_grad=True)
    runs = {"count": 0}

    def two_heads(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        runs["count"] += 1
        return inp.exp().sin(), inp.cos().exp()

    def shared_trunk(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trunk = inp.exp()
        return trunk.sin(), trunk.cos()

    def gradients(grouped: bool) -> tuple[int, list[torch.Tensor]]:
        first, second = checkpoint(two_heads, x, use_reentrant=False)
        runs["count"] = 0
        if grouped:
            with GraphExecGroup():
                g1 = torch.autograd.grad(first.sum(), x, retain_graph=True)[0]
                g2 = torch.autograd.grad(second.sum(), x)[0]
        else:
            g1 = torch.autograd.grad(first.sum(), x, retain_graph=True)[0]
            g2 = torch.autograd.grad(second.sum(), x)[0]
        return runs["count"], [g1, g2]

    separate_runs, separate = gradients(grouped=False)
    grouped_runs, grouped = gradients(grouped=True)

    def overlapping() -> None:
        first, second = checkpoint(shared_trunk, x, use_reentrant=False)
        with GraphExecGroup():
            # Both heads need the saved output of exp: the calls overlap.
            torch.autograd.grad(first.sum(), x, retain_graph=True)
            torch.autograd.grad(second.sum(), x)

    return {
        "recomputations, two separate backward calls": separate_runs,
        "recomputations inside one GraphExecGroup": grouped_runs,
        "same gradients": all(torch.equal(a, b) for a, b in zip(separate, grouped, strict=True)),
        "calls that need the same saved tensor": _error(overlapping).split(" If you are")[0],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(graph_exec_group())
