"""Editing a graph: replace, insert, erase

From torch-tour core/35, torch.fx. Runs on its own; needs torch.

Generated from src/torch_tour/core/t35_fx.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import operator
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


def edit_graph(activation: str = "gelu") -> dict[str, Any]:
    """Swap every ReLU for another activation, insert a node, remove one, then recompile.

    `activation` is "gelu", "tanh" or "sigmoid".
    """
    torch.manual_seed(0)
    model = Net()
    gm = fx.symbolic_trace(model)
    before = gm.code.strip()
    new_fn = {"gelu": torch.nn.functional.gelu, "tanh": torch.tanh, "sigmoid": torch.sigmoid}[
        activation
    ]

    replaced = 0
    # The same activation shows up in three guises. A robust pass handles each.
    for node in list(gm.graph.nodes):
        is_relu_module = node.op == "call_module" and isinstance(
            gm.get_submodule(node.target), nn.ReLU
        )
        is_relu_function = node.op == "call_function" and node.target is torch.relu
        if is_relu_module or is_relu_function:
            # Create the new node right after the old one, point every user of
            # the old node at it, then remove the old node.
            with gm.graph.inserting_after(node):
                new_node = gm.graph.call_function(new_fn, node.args, node.kwargs)
            node.replace_all_uses_with(new_node)
            gm.graph.erase_node(node)
            replaced += 1

    # Insert: scale the input of the last linear layer.
    last = next(n for n in gm.graph.nodes if n.op == "call_module" and n.target == "l2")
    source = last.args[0]
    with gm.graph.inserting_after(source):
        halved = gm.graph.call_function(operator.mul, (source, 0.5))
    last.replace_input_with(source, halved)

    # Erase: a node nobody uses can go. erase_node refuses nodes that still
    # have users, which protects against cutting the graph in two.
    clamp = next(n for n in gm.graph.nodes if n.op == "call_method" and n.target == "clamp")
    add = next(iter(clamp.users))
    other = next(arg for arg in add.args if arg is not clamp)
    try:
        gm.graph.erase_node(clamp)
        refusal = "erased"
    except RuntimeError as err:
        refusal = f"RuntimeError: {str(err)[:90]}"
    add.replace_all_uses_with(other)
    # add and clamp are now dead; this removes every unused node at once.
    gm.graph.eliminate_dead_code()

    # lint checks the invariants (topological order, valid targets, one output).
    gm.graph.lint()
    # The Python code is generated from the graph; recompile() refreshes it.
    gm.recompile()
    # The ReLU module is no longer called, so it can be dropped from the module.
    gm.delete_all_unused_submodules()

    x = torch.randn(3, 4)
    h = new_fn(model.l1(x))
    expected = model.l2(new_fn(h) * 0.5) * model.scale
    return {
        "activations replaced": replaced,
        "erase_node on a node that is still used": refusal,
        "code before": before,
        "code after": gm.code.strip(),
        "submodules left": [name for name, _ in gm.named_children()],
        "edited module computes what the edit says": torch.allclose(gm(x), expected),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(edit_graph())
