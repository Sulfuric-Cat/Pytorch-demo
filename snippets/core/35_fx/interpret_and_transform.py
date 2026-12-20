"""Interpreter and Transformer

From torch-tour core/35, torch.fx. Runs on its own; needs torch.

Generated from src/torch_tour/core/t35_fx.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.fx as fx
from torch import nn


class Net(nn.Module):
    """Small on purpose, but it produces every kind of fx node."""

    def __init__(self) -> None:
        super().__init__()
        self.l1 = nn.Linear(4, 8)
        self.act = nn.ReLU()
        self.l2 = nn.Linear(8, 2)
        self.scale = nn.Parameter(torch.tensor(2.0))

    # No type hints on forward: symbolic_trace copies them into the generated
    # code, and with `from __future__ import annotations` they are strings that
    # come out mangled (`x : _torch_Tensor_`).
    def forward(self, x):
        h = self.act(self.l1(x))  # call_module, twice
        h = torch.relu(h) + h.clamp(min=0)  # call_function, call_method, call_function
        return self.l2(h) * self.scale  # call_module, get_attr, call_function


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


class _Recorder(fx.Interpreter):
    """Runs a graph node by node, noting the output shape and time of each node."""

    def __init__(self, module: fx.GraphModule) -> None:
        super().__init__(module)
        self.records: list[dict[str, Any]] = []

    def run_node(self, n: fx.Node) -> Any:
        start = time.perf_counter()
        result = super().run_node(n)
        elapsed = time.perf_counter() - start
        self.records.append(
            {
                "node": n.name,
                "op": n.op,
                "output shape": tuple(result.shape) if isinstance(result, torch.Tensor) else "",
                "microseconds": round(elapsed * 1e6, 1),
            }
        )
        return result


class _SwapRelu(fx.Transformer):
    """Rebuilds a graph, emitting a different function wherever torch.relu was called."""

    def __init__(self, module: fx.GraphModule, new_fn: Any) -> None:
        super().__init__(module)
        self.new_fn = new_fn

    def call_function(self, target: Any, args: tuple, kwargs: dict) -> Any:
        if target is torch.relu:
            target = self.new_fn
        return super().call_function(target, args, kwargs)


def interpret_and_transform(batch: int = 3) -> dict[str, Any]:
    """Execute a graph with per-node hooks, and rewrite one by re-emitting it."""
    torch.manual_seed(0)
    model = Net()
    gm = fx.symbolic_trace(model)
    x = torch.randn(batch, 4)

    # An Interpreter executes the graph instead of the generated code, so each
    # node can be observed. This is how shape propagation and profilers are built.
    recorder = _Recorder(gm)
    out = recorder.run(x)

    # A Transformer is an Interpreter that runs on Proxies: overriding one of
    # its methods changes what gets written into the new graph.
    swapped = _SwapRelu(gm, torch.sigmoid).transform()
    h = model.act(model.l1(x))
    expected = model.l2(torch.sigmoid(h) + h.clamp(min=0)) * model.scale
    return {
        "per node": recorder.records,
        "interpreter output equals module output": torch.equal(out, model(x)),
        "calls before": _calls(gm.graph),
        "calls after the Transformer": _calls(swapped.graph),
        "transformed module is correct": torch.allclose(swapped(x), expected),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(interpret_and_transform())
