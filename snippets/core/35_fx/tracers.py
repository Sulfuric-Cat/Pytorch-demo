"""Proxy, custom Tracer and torch.fx.wrap

From torch-tour core/35, torch.fx. Runs on its own; needs torch.

Generated from src/torch_tour/core/t35_fx.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.fx as fx
from torch import nn


def scaled_tanh(x: torch.Tensor, k: float) -> torch.Tensor:
    """A helper with Python logic that symbolic tracing cannot run on a Proxy."""
    if k <= 0:
        raise ValueError("k must be positive")
    return torch.tanh(x) * k


class Block(nn.Module):
    """A user-defined submodule, to show what "leaf module" means."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.linear = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.linear(x))


class Stack(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = Block(4)
        self.second = Block(4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return scaled_tanh(self.second(self.first(x)), 2.0)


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


class _LeafBlocks(fx.Tracer):
    """A tracer that treats our Block as one opaque call instead of tracing into it."""

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        return isinstance(m, Block) or super().is_leaf_module(m, module_qualified_name)


def tracers() -> dict[str, Any]:
    """Decide how deep tracing goes: into user modules, and into plain functions."""
    model = Stack()
    default = fx.symbolic_trace(model)
    # The default tracer stops at torch.nn modules and traces through user modules.
    # A custom tracer returns a Graph; pairing it with the root makes a GraphModule.
    graph = _LeafBlocks().trace(model)
    coarse = fx.GraphModule(model, graph)

    seen: dict[str, str] = {}

    def probe(x: torch.Tensor) -> torch.Tensor:
        # During tracing x is a Proxy: operations on it are recorded, and each
        # result is a new Proxy wrapping the Node that was just created.
        y = x.neg() + 1
        seen["type of x"] = type(x).__name__
        seen["y is a Proxy for node"] = y.node.name if isinstance(y, fx.Proxy) else "?"
        seen["y.node.op"] = y.node.op
        return y

    fx.symbolic_trace(probe)
    x = torch.ones(2, 4)
    return {
        "default tracer: calls": _calls(default.graph),
        "Block as a leaf: calls": _calls(coarse.graph),
        # scaled_tanh was registered with torch.fx.wrap, so it stays one node in
        # both graphs although it is a plain Python function with an `if` inside.
        "wrapped helper is one node": "scaled_tanh" in _calls(default.graph),
        "both graphs agree with the module": bool(
            torch.equal(default(x), model(x)) and torch.equal(coarse(x), model(x))
        ),
        "inside a traced function": seen,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(tracers())
