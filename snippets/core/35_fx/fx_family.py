"""One data structure, three producers

From torch-tour core/35, torch.fx. Runs on its own; needs torch.

Generated from src/torch_tour/core/t35_fx.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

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


def fx_family() -> list[dict[str, Any]]:
    """symbolic_trace, torch.compile and torch.export all produce FX GraphModules."""
    torch.manual_seed(0)
    model = Net()
    x = torch.randn(3, 4)
    captured: list[fx.GraphModule] = []

    def backend(gm: fx.GraphModule, example_inputs: list[torch.Tensor]) -> Any:
        # A torch.compile backend receives the graph Dynamo captured; keeping
        # it and returning its forward runs it unchanged (see core/32).
        captured.append(gm)
        return gm.forward

    try:
        torch.compile(model, backend=backend)(x)
    finally:
        torch.compiler.reset()
    exported = torch.export.export(model, (x,))
    traced = fx.symbolic_trace(model)

    def describe(name: str, gm: fx.GraphModule, note: str) -> dict[str, Any]:
        ops = sorted({node.op for node in gm.graph.nodes})
        return {
            "producer": name,
            "is a GraphModule": isinstance(gm, fx.GraphModule),
            "opcodes": ", ".join(ops),
            "calls": ", ".join(_calls(gm.graph)),
            "note": note,
        }

    return [
        describe(
            "fx.symbolic_trace",
            traced,
            "torch-level calls, modules kept as call_module, no shapes",
        ),
        describe(
            "torch.compile (graph given to the backend)",
            captured[0],
            "torch-level calls, parameters lifted to inputs, guarded by Dynamo",
        ),
        describe(
            "torch.export (ep.graph_module)",
            exported.graph_module,
            "ATen operators only, parameters lifted to inputs, shapes in node.meta",
        ),
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(fx_family())
