"""Gradient flow through a small expression

From torch-tour core/14, Autograd mechanics and the graph. Runs on its own; needs torch.

Generated from src/torch_tour/core/t14_autograd.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.autograd import graph as autograd_graph


def gradient_flow(
    w: float = 1.5, x: float = 2.0, b: float = -1.0, target: float = 0.5
) -> dict[str, Any]:
    """Values (forward) and gradients (backward) on every node of one neuron.

    loss = (tanh(w·x + b) − target)². Each node's gradient is the gradient of
    its consumer times the local derivative: the chain rule, one edge at a time.
    """
    leaves = {
        "w": torch.tensor(w, requires_grad=True),
        "x": torch.tensor(x, requires_grad=True),
        "b": torch.tensor(b, requires_grad=True),
    }
    wx = leaves["w"] * leaves["x"]
    z = wx + leaves["b"]
    a = torch.tanh(z)
    err = a - target
    loss = err**2
    named = {**leaves, "w·x": wx, "z = w·x + b": z, "a = tanh(z)": a, "a − target": err}
    named["loss"] = loss
    for t in named.values():
        if not t.is_leaf:
            # Intermediate gradients are dropped unless asked for.
            t.retain_grad()
    loss.backward()

    # Read the structure from the graph instead of repeating it by hand:
    # map each node back to the tensor it produced, then follow next_functions.
    by_node: dict[Any, str] = {}
    for name, t in named.items():
        edge = autograd_graph.get_gradient_edge(t)
        by_node[edge.node] = name
    edges = []
    for name, t in named.items():
        if t.grad_fn is None:
            continue
        for parent, _ in t.grad_fn.next_functions:
            # `target` is a constant: its slot is None and it gets no node.
            if parent is not None:
                edges.append((by_node[parent], name))
    nodes = [
        {
            "name": name,
            "op": "leaf" if t.is_leaf else t.grad_fn.name().removesuffix("Backward0"),
            "value": t.item(),
            "grad": t.grad.item(),
        }
        for name, t in named.items()
    ]
    return {"nodes": nodes, "edges": edges, "target": target}


if __name__ == "__main__":
    from pprint import pprint

    pprint(gradient_flow())
