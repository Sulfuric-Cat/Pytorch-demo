"""Limits of symbolic tracing

From torch-tour core/35, torch.fx. Runs on its own; needs torch.

Generated from src/torch_tour/core/t35_fx.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.fx as fx
from torch import nn


def _target(target: Any) -> str:
    """A short readable name for a node target."""
    if isinstance(target, str):
        return target
    text = str(target)
    if text.startswith("<"):  # builtins print as "<built-in function add>"
        return getattr(target, "__name__", text)
    return text


def _calls(graph: fx.Graph) -> list[str]:
    return [_target(node.target) for node in graph.nodes if node.op.startswith("call")]


def tracing_limits() -> list[dict[str, str]]:
    """What a Proxy cannot do, with the real errors, and the usual ways around them."""

    class BranchOnData(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2 if x.sum() > 0 else x

    class BranchOnFlag(nn.Module):
        def forward(self, x: torch.Tensor, flag: bool = True) -> torch.Tensor:
            return x * 2 if flag else x - 1

    class LoopOverSize(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for i in range(x.shape[0]):
                x = x + i
            return x

    class UsesLen(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.reshape(len(x), -1)

    class LoopOverConstant(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for i in range(3):
                x = x + i
            return x

    def attempt(module: nn.Module, **kwargs: Any) -> str:
        try:
            # Tracing never sees a tensor: whatever needs a real value (a bool
            # for `if`, an int for range) fails right here, not at run time.
            gm = fx.symbolic_trace(module, **kwargs)
        except Exception as err:
            return f"{type(err).__name__}: {str(err)[:150]}"
        return "traced: " + ", ".join(_calls(gm.graph))

    return [
        {
            "case": "if on tensor values",
            "outcome": attempt(BranchOnData()),
            "why / fix": "a Proxy has no value; use torch.where, or torch.export with torch.cond",
        },
        {
            "case": "if on a bool argument",
            "outcome": attempt(BranchOnFlag()),
            "why / fix": "every argument is a Proxy by default",
        },
        {
            "case": "... with concrete_args={'flag': False}",
            "outcome": attempt(BranchOnFlag(), concrete_args={"flag": False}),
            "why / fix": "the value is baked in and an assert guards it",
        },
        {
            "case": "range(x.shape[0])",
            "outcome": attempt(LoopOverSize()),
            "why / fix": "sizes are Proxies too: symbolic_trace has no shape information",
        },
        {
            "case": "len(x)",
            "outcome": attempt(UsesLen()),
            "why / fix": "builtins need torch.fx.wrap to be recorded",
        },
        {
            "case": "range(3)",
            "outcome": attempt(LoopOverConstant()),
            "why / fix": "Python-only control flow just runs: the loop is unrolled",
        },
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(tracing_limits())
