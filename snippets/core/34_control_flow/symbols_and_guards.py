"""Where symbols appear and how they create guards

From torch-tour core/34, Control flow operators and symbolic numbers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t34_control_flow.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.export import Dim
from torch.fx.experimental.proxy_tensor import make_fx


def _quiet() -> contextlib.ExitStack:
    """Silence stdout, stderr and warnings: failed traces print the partial graph."""
    stack = contextlib.ExitStack()
    sink = io.StringIO()
    stack.enter_context(contextlib.redirect_stdout(sink))
    stack.enter_context(contextlib.redirect_stderr(sink))
    stack.enter_context(warnings.catch_warnings())
    warnings.simplefilter("ignore")
    return stack


def symbols_and_guards(batch: int = 3) -> dict[str, Any]:
    """Symbols in an exported program, and the guard a branch on a size leaves behind."""

    class Flatten(nn.Module):
        def forward(self, x: torch.Tensor, k: int) -> torch.Tensor:
            return x.reshape(-1)[:k] * x.shape[0]

    x = torch.zeros(batch, 4)
    with _quiet():
        ep = torch.export.export(
            Flatten(),
            (x, 2),
            # A Python int argument can be symbolic too.
            dynamic_shapes={"x": {0: Dim("batch", min=2, max=10)}, "k": Dim.DYNAMIC},
        )
    symbolic_nodes = {
        node.name: f"{type(node.meta['val']).__name__} {node.meta['val']}"
        for node in ep.graph.nodes
        if isinstance(node.meta.get("val"), torch.SymInt | torch.SymFloat | torch.SymBool)
    }

    def branches(t: torch.Tensor) -> torch.Tensor:
        # A Python `if` needs an answer now. The tracer uses the example's size
        # to choose, and records the choice as a guard on the symbol.
        if t.shape[0] > 2:
            return t * 2
        return t

    def branch_free(t: torch.Tensor) -> torch.Tensor:
        return t * torch.sym_ite(t.shape[0] > 2, 2, 1)

    def guards_of(fn: Callable) -> list[str]:
        gm = make_fx(fn, tracing_mode="symbolic")(torch.zeros(batch, 4))
        placeholder = next(n for n in gm.graph.nodes if n.op == "placeholder")
        shape_env = placeholder.meta["val"].shape[0].node.shape_env
        return [str(guard.expr) for guard in shape_env.guards]

    return {
        "input shapes in the exported program": {
            node.name: str(tuple(node.meta["val"].shape))
            for node in ep.graph.nodes
            if node.op == "placeholder" and isinstance(node.meta["val"], torch.Tensor)
        },
        "graph inputs": [type(spec.arg).__name__ for spec in ep.graph_signature.input_specs],
        "nodes that carry a symbolic number": symbolic_nodes,
        "range_constraints": {str(k): str(v) for k, v in ep.range_constraints.items()},
        "guards after `if t.shape[0] > 2`": guards_of(branches),
        "guards with torch.sym_ite instead": guards_of(branch_free),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(symbols_and_guards())
