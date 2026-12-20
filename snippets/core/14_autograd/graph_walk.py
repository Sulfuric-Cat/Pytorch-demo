"""The graph autograd records

From torch-tour core/14, Autograd mechanics and the graph. Runs on its own; needs torch.

Generated from src/torch_tour/core/t14_autograd.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.autograd import graph as autograd_graph


def _shape(t: torch.Tensor) -> str:
    return "x".join(map(str, t.shape)) or "scalar"


EXPRESSIONS = ("mse of a linear layer", "shared subexpression", "branch with detach")


def _build_expression(name: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    g = torch.Generator().manual_seed(0)
    if name == "mse of a linear layer":
        w = torch.randn(3, 2, generator=g, requires_grad=True)
        b = torch.zeros(3, requires_grad=True)
        x = torch.randn(4, 2, generator=g)
        target = torch.randn(4, 3, generator=g)
        return ((x @ w.T + b - target) ** 2).mean(), {"w": w, "b": b}
    if name == "shared subexpression":
        a = torch.randn(3, generator=g, requires_grad=True)
        h = a.exp()
        # h feeds two operations: its node gets two outgoing edges, and backward
        # sums the two gradients that arrive there.
        return (h * h.sin()).sum(), {"a": a}
    if name == "branch with detach":
        a = torch.randn(3, generator=g, requires_grad=True)
        b = torch.randn(3, generator=g, requires_grad=True)
        # The detached branch is a constant to autograd: no edge leads into it.
        return (a * b + (a * 2).detach() * b).sum(), {"a": a, "b": b}
    raise ValueError(f"unknown expression {name!r}; choose one of {EXPRESSIONS}")


def graph_walk(expression: str = "mse of a linear layer") -> dict[str, Any]:
    """Walk the graph behind a loss with the `torch.autograd.graph.Node` API.

    A tensor's `grad_fn` is the node that produced it. Each node knows the nodes
    of its inputs (`next_functions`) and holds the tensors its derivative
    formula needs (`_saved_*`). Those saved tensors are the memory cost of
    training, which is why they are listed per node here.
    """
    loss, leaves = _build_expression(expression)
    leaf_names = {id(t): name for name, t in leaves.items()}
    ids: dict[autograd_graph.Node, int] = {}
    nodes: list[dict[str, Any]] = []
    edges: list[tuple[int, int]] = []

    def visit(fn: autograd_graph.Node) -> int:
        if fn in ids:
            return ids[fn]
        ids[fn] = len(ids)
        row: dict[str, Any] = {"id": ids[fn], "name": fn.name(), "leaf": "", "saved": {}}
        if hasattr(fn, "variable"):
            # AccumulateGrad is the node of a leaf: it adds what arrives to .grad.
            var = fn.variable
            row["leaf"] = f"{leaf_names.get(id(var), 'leaf')} ({_shape(var)})"
        for attr in dir(fn):
            # _raw_saved_* are the same tensors still in packed form; skip them.
            if attr.startswith("_saved_"):
                value = getattr(fn, attr)
                if isinstance(value, torch.Tensor):
                    row["saved"][attr[7:]] = f"tensor {_shape(value)}"
        nodes.append(row)
        # An entry is (None, 0) for an input that needs no gradient (a constant).
        for parent, _input_nr in fn.next_functions:
            if parent is not None:
                edges.append((visit(parent), ids[fn]))
        return ids[fn]

    visit(loss.grad_fn)
    saved = [s for row in nodes for s in row["saved"].values()]
    return {
        "nodes": nodes,
        "edges": edges,
        "root": f"{loss.grad_fn.name()} (is a Node: {isinstance(loss.grad_fn, autograd_graph.Node)})",
        "node count": len(nodes),
        "saved tensors": len(saved),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(graph_walk())
