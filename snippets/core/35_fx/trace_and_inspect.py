"""symbolic_trace: a module becomes a Graph

From torch-tour core/35, torch.fx. Runs on its own; needs torch.

Generated from src/torch_tour/core/t35_fx.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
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


def _rows(graph: fx.Graph) -> list[dict[str, Any]]:
    """A graph as plain rows; the same columns print_tabular shows, plus the users."""
    rows = []
    for node in graph.nodes:
        meta = node.meta.get("tensor_meta")
        rows.append(
            {
                "name": node.name,
                "op": node.op,
                "target": _target(node.target),
                "inputs": [arg.name for arg in node.all_input_nodes],
                "args": str(node.args),
                "kwargs": str(node.kwargs),
                "users": [user.name for user in node.users],
                "shape": "×".join(map(str, meta.shape)) if hasattr(meta, "shape") else "",
            }
        )
    return rows


def trace_and_inspect() -> dict[str, Any]:
    """Trace a module and read the result as code, as a table and node by node."""
    torch.manual_seed(0)
    model = Net()
    # Tracing calls forward once with Proxy objects instead of tensors. Every
    # operation on a Proxy adds a Node; no real computation happens.
    gm = fx.symbolic_trace(model)
    x = torch.randn(3, 4)

    table = ""
    if importlib.util.find_spec("tabulate") is not None:
        # print_tabular needs the optional tabulate package and prints to stdout.
        with contextlib.redirect_stdout(io.StringIO()) as out:
            gm.graph.print_tabular()
        table = out.getvalue()
    first_call = next(node for node in gm.graph.nodes if node.op == "call_module")
    return {
        "type": f"{type(gm).__name__}, a subclass of GraphModule: {isinstance(gm, fx.GraphModule)}",
        # The generated forward. It is ordinary Python, regenerated from the graph.
        "code": gm.code.strip(),
        "print_tabular": table or "(install tabulate to enable Graph.print_tabular)",
        "nodes": _rows(gm.graph),
        "opcodes used": sorted({node.op for node in gm.graph.nodes}),
        "format_node of the first call": first_call.format_node(),
        "its args and kwargs": f"{first_call.args} {first_call.kwargs}",
        # A GraphModule is still an nn.Module with the original parameters.
        "parameters": [name for name, _ in gm.named_parameters()],
        "same output as the original": torch.equal(gm(x), model(x)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(trace_and_inspect())
