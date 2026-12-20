"""Bundled passes: shapes, splitting, partitioning, pass manager

From torch-tour core/35, torch.fx. Runs on its own; needs torch.

Generated from src/torch_tour/core/t35_fx.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import importlib.util
from typing import Any

import torch
import torch.fx as fx
from torch import nn
from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner
from torch.fx.passes.infra.pass_base import PassResult
from torch.fx.passes.infra.pass_manager import PassManager, this_before_that_pass_constraint
from torch.fx.passes.operator_support import create_op_support
from torch.fx.passes.shape_prop import ShapeProp
from torch.fx.passes.split_module import split_module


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


def passes_tour(batch: int = 3) -> dict[str, Any]:
    """Run a few of the passes that ship in torch.fx.passes on one traced module."""
    torch.manual_seed(0)
    model = Net()
    x = torch.randn(batch, 4)

    # --- ShapeProp: run once with a real input, store shape and dtype on each node.
    gm = fx.symbolic_trace(model)
    ShapeProp(gm).propagate(x)
    shapes = {
        node.name: f"{tuple(node.meta['tensor_meta'].shape)} {node.meta['tensor_meta'].dtype}"
        for node in gm.graph.nodes
    }
    # Each entry is a TensorMetadata named tuple (shape, dtype, requires_grad, stride, ...).
    metadata_type = type(next(iter(gm.graph.nodes)).meta["tensor_meta"]).__name__

    # --- split_module: cut the graph into submodules by a function of the node.
    # Here everything up to the first activation is part 0, the rest part 1.
    order = {node.name: i for i, node in enumerate(gm.graph.nodes)}
    boundary = order["act"]
    parts = split_module(gm, model, lambda node: 0 if order[node.name] <= boundary else 1)
    split = {name: _calls(child.graph) for name, child in parts.named_children()}

    # --- Partitioning by capability: which nodes could a backend take over?
    # This pretend backend supports function and method calls but no modules.
    support = create_op_support(
        lambda submodules, node: node.op in ("call_function", "call_method")
    )
    partitioner = CapabilityBasedPartitioner(
        fx.symbolic_trace(model), support, allows_single_node_partition=True
    )
    partitions = [sorted(node.name for node in p.nodes) for p in partitioner.propose_partitions()]

    # --- PassManager: order passes by constraints and run them until done.
    log: list[str] = []

    def drop_identity_clamp(module: fx.GraphModule) -> PassResult:
        """relu output is never negative, so a clamp(min=0) after it does nothing."""
        log.append("drop_identity_clamp")
        changed = False
        for node in module.graph.find_nodes(op="call_method", target="clamp"):
            node.replace_all_uses_with(node.args[0])
            module.graph.erase_node(node)
            changed = True
        module.recompile()
        return PassResult(module, changed)

    def lint(module: fx.GraphModule) -> PassResult:
        log.append("lint")
        module.graph.lint()
        return PassResult(module, False)

    manager = PassManager(
        # Listed in the wrong order on purpose: the constraint puts lint last.
        passes=[lint, drop_identity_clamp],
        constraints=[this_before_that_pass_constraint(drop_identity_clamp, lint)],
        steps=1,
    )
    result = manager(fx.symbolic_trace(model))

    # --- Graph drawing needs the optional pydot package (and Graphviz).
    if importlib.util.find_spec("pydot") is None:
        drawing = "skipped: torch.fx.passes.graph_drawer.FxGraphDrawer needs the pydot package"
    else:
        from torch.fx.passes.graph_drawer import FxGraphDrawer

        dot = FxGraphDrawer(gm, "net").get_dot_graph()
        drawing = f"pydot graph with {len(dot.get_nodes())} nodes"
    return {
        "ShapeProp": shapes,
        "type of node.meta['tensor_meta']": metadata_type,
        "split_module": split,
        "split result equals original": torch.equal(parts(x), model(x)),
        "partitions a function-only backend could take": partitions,
        "PassManager ran": log,
        "graph changed": result.modified,
        "calls after the passes": _calls(result.graph_module.graph),
        "still correct": torch.allclose(result.graph_module(x), model(x)),
        "graph_drawer": drawing,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(passes_tour())
