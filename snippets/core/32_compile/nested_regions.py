"""nested_compile_region: compile a repeated block once

From torch-tour core/32, torch.compile. Runs on its own; needs torch.

Generated from src/torch_tour/core/t32_compile.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch._dynamo
import torch._inductor
from torch import nn


def _target(target: Any) -> str:
    """A short readable name for an fx node target."""
    if isinstance(target, str):
        return target
    text = str(target)
    if text.startswith("<"):  # builtins print as "<built-in function add>"
        return getattr(target, "__name__", text)
    return text


def _rows(gm: torch.fx.GraphModule) -> list[dict[str, Any]]:
    """An fx graph as plain rows: one dict per node."""
    return [
        {
            "name": node.name,
            "op": node.op,
            "target": _target(node.target),
            "inputs": [arg.name for arg in node.all_input_nodes],
        }
        for node in gm.graph.nodes
    ]


def _recorder() -> tuple[list[torch.fx.GraphModule], Any]:
    """A backend that keeps every graph it is given and runs it unchanged.

    A backend is any callable `(GraphModule, example_inputs) -> callable`.
    Returning `gm.forward` means "run the captured graph as ordinary Python",
    which is exactly what backend="eager" does, so the number of graphs
    collected is the number of compilations.
    """
    graphs: list[torch.fx.GraphModule] = []

    def backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
        graphs.append(gm)
        return gm.forward

    return graphs, backend


class _Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.linear = nn.Linear(width, width)

    @torch.compiler.nested_compile_region
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.linear(x))


def nested_regions(blocks: int = 4, width: int = 8) -> dict[str, Any]:
    """Mark a repeated block so its graph is stamped out instead of traced again."""
    torch.manual_seed(0)
    model = nn.Sequential(*[_Block(width) for _ in range(blocks)])
    x = torch.randn(2, width)
    graphs, backend = _recorder()
    try:
        out = torch.compile(model, backend=backend)(x)
    finally:
        torch.compiler.reset()
    gm = graphs[0]
    invoked = [
        node.args[0].target
        for node in gm.graph.nodes
        if node.op == "call_function" and "invoke_subgraph" in _target(node.target)
    ]
    return {
        "blocks in the model": blocks,
        "graphs compiled": len(graphs),
        # Each reuse is one call of the same subgraph with that block's weights.
        "invoke_subgraph calls": len(invoked),
        "distinct subgraphs they call": sorted(set(invoked)),
        "result equals eager": torch.allclose(out, model(x)),
        "outer graph (calls only)": [
            row["target"] for row in _rows(gm) if row["op"].startswith("call")
        ],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(nested_regions())
