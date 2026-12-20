"""Building a graph by hand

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


def build_by_hand(width: int = 4) -> dict[str, Any]:
    """Create a Graph node by node and wrap it in a GraphModule, without tracing anything."""
    torch.manual_seed(0)
    graph = fx.Graph()
    # Each builder method appends one Node and returns it; passing a Node as an
    # argument is what draws the edge.
    x = graph.placeholder("x")
    hidden = graph.call_module("proj", (x,))
    activated = graph.call_function(torch.tanh, (hidden,))
    graph.output(activated)
    graph.lint()

    # A GraphModule needs a root that owns the things the graph refers to: an
    # nn.Module, or a dict from target name to value.
    gm = fx.GraphModule({"proj": nn.Linear(width, width)}, graph)
    # Submodules can also be attached afterwards, then called from new nodes.
    gm.add_submodule("norm", nn.LayerNorm(width))
    output = next(node for node in gm.graph.nodes if node.op == "output")
    with gm.graph.inserting_after(activated):
        normed = gm.graph.call_module("norm", (activated,))
    output.replace_input_with(activated, normed)
    gm.recompile()

    sample = torch.randn(2, width)
    expected = gm.norm(torch.tanh(gm.proj(sample)))
    return {
        # python_code is what recompile() uses: the source of forward and its globals.
        "graph.python_code('self').src": gm.graph.python_code("self").src.strip(),
        # print_readable shows the same as a class, the form torch.export prints.
        "print_readable": gm.print_readable(print_output=False),
        "nodes": _rows(gm.graph),
        "runs and matches": torch.equal(gm(sample), expected),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(build_by_hand())
