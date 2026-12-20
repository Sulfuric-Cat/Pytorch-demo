"""Compiled graphs: region_activation_memory_budget

From torch-tour core/18, Gradient checkpointing. Runs on its own; needs torch.

Generated from src/torch_tour/core/t18_checkpoint.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def compiled_memory_budget(
    depth: int = 6, width: int = 32, budgets: tuple[float, ...] = (1.0, 0.5, 0.0)
) -> dict[str, Any]:
    """Let the compiler decide what to save, given a memory budget.

    Under `torch.compile` the forward and backward graphs are known in advance,
    so the save-or-recompute decision is made by a partitioner instead of by
    wrapping functions. The budget is a ratio: 1.0 saves what the default
    strategy saves, 0.0 saves as little as full checkpointing of the region.
    Prototype feature; it raises outside a compiled region.
    """
    from torch.autograd.graph import region_activation_memory_budget

    torch.manual_seed(0)
    layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth)])
    x = torch.randn(16, width)
    owned = {p.data_ptr() for p in layers.parameters()} | {x.data_ptr()}

    def make(budget: float) -> Callable[[torch.Tensor], torch.Tensor]:
        def forward(inp: torch.Tensor) -> torch.Tensor:
            # The context must cover every operation of the compiled graph.
            with region_activation_memory_budget(budget):
                for layer in layers:
                    inp = torch.tanh(layer(inp))
                return inp.sum()

        return forward

    rows, reference, same = [], None, True
    try:
        for budget in budgets:
            # A fresh compile per budget: the decision is baked into the graph.
            torch.compiler.reset()
            loss = torch.compile(make(budget))(x)
            # The compiled backward is one node; its saved tensors are what the
            # partitioner chose to keep. Parameters and the input are alive
            # anyway, so only the remaining tensors count as activation memory.
            activations = [t for t in loss.grad_fn.saved_tensors if t.data_ptr() not in owned]
            layers.zero_grad()
            loss.backward()
            gradient = layers[0].weight.grad.clone()
            reference = gradient if reference is None else reference
            same = same and torch.allclose(gradient, reference, atol=1e-6)
            rows.append(
                {
                    "budget": budget,
                    "activations saved": len(activations),
                    "kilobytes saved": sum(t.nbytes for t in activations) / 1024,
                }
            )
    finally:
        # Compiled code is cached process-wide; do not leave this demo's behind.
        torch.compiler.reset()
    return {
        "rows": rows,
        "gradients identical for every budget": bool(same),
        "outside torch.compile": _error(lambda: region_activation_memory_budget(0.5).__enter__()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(compiled_memory_budget())
