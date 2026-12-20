"""Hooks on graph nodes

From torch-tour core/14, Autograd mechanics and the graph. Runs on its own; needs torch.

Generated from src/torch_tour/core/t14_autograd.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.autograd import graph as autograd_graph


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def node_hooks() -> dict[str, Any]:
    """Hooks, edges and metadata of `torch.autograd.graph.Node`, no modules involved.

    Tensor hooks need the tensor; node hooks work on the graph alone, which is
    what tools use that only see a loss (profilers, attribution, checkpointing).
    """
    log: list[str] = []
    a = torch.tensor([1.0, 2.0], requires_grad=True)
    b = a.exp()
    c = b * a
    loss = c.sum()
    node = c.grad_fn

    # A prehook sees the gradients flowing into the node (w.r.t. its outputs),
    # a hook sees both sides once the node has run.
    node.register_prehook(
        lambda grad_outputs: log.append(f"prehook {node.name()}: grad_outputs {_fmt(grad_outputs)}")
    )
    node.register_hook(
        lambda grad_inputs, grad_outputs: log.append(
            f"hook {node.name()}: grad_inputs {_fmt(grad_inputs)}"
        )
    )
    # metadata is a free dict per node, for tools that annotate a graph.
    node.metadata["note"] = "product of exp(a) and a"

    # A GradientEdge names a place in the graph without holding the tensor, so
    # the gradient of an intermediate can be requested after `b` itself is gone.
    edge = autograd_graph.get_gradient_edge(b)
    # Fires once with the gradients of several tensors together.
    autograd_graph.register_multi_grad_hook(
        (b, c), lambda grads: log.append(f"multi-grad hook: {_fmt(grads)}")
    )

    def after_backward(_grad: torch.Tensor) -> None:
        # Only legal during backward; runs when the whole pass has finished.
        autograd_graph.queue_callback(lambda: log.append("queue_callback: backward finished"))

    a.register_hook(after_backward)
    (grad_b,) = torch.autograd.grad(loss, [edge], retain_graph=True)
    log.append("--- torch.autograd.grad(loss, [edge]) done; now loss.backward() ---")
    loss.backward()

    created: list[str] = []
    # Called for every node at the moment it is built, including the
    # AccumulateGrad node of a leaf the first time the leaf is used.
    with autograd_graph.node_creation_hook(lambda new: created.append(new.name())):
        fresh = torch.ones(2, requires_grad=True)
        (fresh * 2).exp().sum()
    return {
        "log": log,
        "edge": f"GradientEdge(node={edge.node.name()}, output_nr={edge.output_nr})",
        "isinstance(edge, GradientEdge)": isinstance(edge, autograd_graph.GradientEdge),
        "gradient at the edge (dloss/db = a)": grad_b,
        "node.metadata": dict(node.metadata),
        "nodes seen by node_creation_hook": created,
        "queue_callback outside backward": _error(
            lambda: autograd_graph.queue_callback(lambda: None)
        ),
    }


def _fmt(grads: Any) -> str:
    return str([None if g is None else g.tolist() for g in grads])


if __name__ == "__main__":
    from pprint import pprint

    pprint(node_hooks())
