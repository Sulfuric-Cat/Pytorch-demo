"""torch.cond inside torch.export

From torch-tour core/34, Control flow operators and symbolic numbers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t34_control_flow.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from typing import Any

import torch
from torch import nn
from torch.export import Dim


def _quiet() -> contextlib.ExitStack:
    """Silence stdout, stderr and warnings: failed traces print the partial graph."""
    stack = contextlib.ExitStack()
    sink = io.StringIO()
    stack.enter_context(contextlib.redirect_stdout(sink))
    stack.enter_context(contextlib.redirect_stderr(sink))
    stack.enter_context(warnings.catch_warnings())
    warnings.simplefilter("ignore")
    return stack


def _cos(t: torch.Tensor) -> torch.Tensor:
    return t.cos()


def _sin(t: torch.Tensor) -> torch.Tensor:
    return t.sin()


class _DataCond(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cond(x.sum() > 0, lambda t: t.cos() + 1, _sin, (x,))


class _ShapeCond(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cond(x.shape[0] > 4, _cos, _sin, (x,))


def cond_exported(predicate: str = "data") -> dict[str, Any]:
    """Export a module that uses cond and look at where the branches went.

    `predicate` is "data" (depends on tensor values), "dynamic shape" (depends
    on a size declared dynamic) or "static shape" (depends on a fixed size).
    """
    x = torch.linspace(-1, 2, 6)
    with _quiet():
        if predicate == "data":
            ep = torch.export.export(_DataCond(), (x,))
        elif predicate == "dynamic shape":
            ep = torch.export.export(_ShapeCond(), (x,), dynamic_shapes={"x": {0: Dim.DYNAMIC}})
        else:
            # With a static shape the predicate is a plain Python bool while
            # tracing, so one branch is baked in and no cond remains.
            ep = torch.export.export(_ShapeCond(), (x,))
    branches = {name: child.code.strip() for name, child in ep.graph_module.named_children()}
    module = ep.module()
    reference = _DataCond() if predicate == "data" else _ShapeCond()
    checks = {}
    for label, sample in (("example input", x), ("negated input", -x)):
        checks[label] = torch.allclose(module(sample), reference(sample))
    if predicate != "data":
        short = torch.ones(3)
        try:
            checks["length 3"] = torch.allclose(module(short), reference(short))
        except Exception as err:
            checks["length 3"] = f"{type(err).__name__}: {str(err).splitlines()[0]}"
    torch.compiler.reset()
    return {
        "top-level graph": ep.graph_module.code.strip(),
        "branch subgraphs": branches,
        "cond operators in the graph": sum(
            node.op == "call_function" and str(node.target) == "cond" for node in ep.graph.nodes
        ),
        "program agrees with eager on": checks,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(cond_exported())
