"""Controlling what is traced

From torch-tour core/32, torch.compile. Runs on its own; needs torch.

Generated from src/torch_tour/core/t32_compile.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch._dynamo
import torch._inductor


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


def tracing_controls() -> dict[str, Any]:
    """disable, allow_in_graph, nonstrict_trace and assume_constant_result on one helper."""

    def helper(x: torch.Tensor) -> torch.Tensor:
        return x * 2 + 1

    def calls(wrapped: Any) -> list[str]:
        graphs, backend = _recorder()

        def f(x: torch.Tensor) -> torch.Tensor:
            return wrapped(x.sin()).relu()

        try:
            torch.compile(f, backend=backend)(torch.ones(3))
        finally:
            torch.compiler.reset()
        return [
            " → ".join(row["target"] for row in _rows(g) if row["op"].startswith("call"))
            for g in graphs
        ]

    def opaque(x: torch.Tensor) -> torch.Tensor:
        return x * 2 + 1

    # allow_in_graph: Dynamo does not look inside; the call becomes one graph
    # node. AOTAutograd still traces through it, so it must be pure tensor code.
    torch.compiler.allow_in_graph(opaque)

    # nonstrict_trace is the newer form of the same idea, with support for
    # pytree inputs and nn.Module arguments.
    @torch.compiler.nonstrict_trace
    def leaf(x: torch.Tensor) -> torch.Tensor:
        return x * 2 + 1

    # disable: the function always runs as ordinary Python, splitting the graph in two.
    @torch.compiler.disable
    def python_only(x: torch.Tensor) -> torch.Tensor:
        return x * 2 + 1

    # assume_constant_result: the call is evaluated once at trace time and its
    # value is baked in. Nothing checks that it stays constant.
    state = {"k": 3}

    @torch.compiler.assume_constant_result
    def read_k() -> int:
        return state["k"]

    def uses_k(x: torch.Tensor) -> torch.Tensor:
        return x * read_k()

    try:
        compiled = torch.compile(uses_k, backend="eager")
        before = compiled(torch.ones(2)).tolist()
        state["k"] = 5
        stale = compiled(torch.ones(2)).tolist()
    finally:
        torch.compiler.reset()

    return {
        "ops in each captured graph": {
            "plain helper (inlined)": calls(helper),
            "allow_in_graph": calls(opaque),
            "nonstrict_trace": calls(leaf),
            "disable (two graphs)": calls(python_only),
        },
        "assume_constant_result: k=3": before,
        "after k=5, compiled (stale)": stale,
        "after k=5, eager": uses_k(torch.ones(2)).tolist(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(tracing_controls())
