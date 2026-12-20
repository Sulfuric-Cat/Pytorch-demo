"""switch, scan, map and associative_scan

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
from torch._higher_order_ops import map as hop_map
from torch._higher_order_ops import scan
from torch._higher_order_ops.associative_scan import associative_scan
from torch._higher_order_ops.switch import switch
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


def other_operators(n: int = 5) -> dict[str, Any]:
    """The other structured operators of torch._higher_order_ops, run eagerly.

    All are prototypes with their own page under "Control Flow Operators"; unlike
    cond and while_loop they have no alias in the torch namespace in 2.15.
    """
    x = torch.linspace(0, 1, 4)
    xs = torch.arange(1, n + 1, dtype=torch.float32)

    def running_sum(carry: torch.Tensor, item: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        total = carry + item
        # Outputs may not alias each other, hence the clone.
        return total, total.clone()

    class Scan(nn.Module):
        def forward(self, xs: torch.Tensor) -> torch.Tensor:
            return scan(running_sum, init=torch.zeros_like(xs[0]), xs=xs)[1]

    try:
        with _quiet():
            branches = [_cos, _sin, lambda t: t * 0]
            # switch is cond with N branches; an index past the end is clamped.
            picked = [switch(torch.tensor(i), branches, (x,)) for i in range(4)]
            # scan threads a carry through the rows: a loop with a known length
            # that stays one node in the graph instead of being unrolled.
            carry, sums = scan(running_sum, init=torch.zeros(()), xs=xs)
            # map applies a function to every slice along the first dimension.
            mapped = hop_map(lambda row: row.sin() + row.cos(), torch.ones(3, 4))
            # associative_scan may regroup the combine calls (a tree instead of
            # a chain), which is only valid for associative functions.
            products = associative_scan(lambda a, b: a * b, xs, dim=0, combine_mode="generic")
            ep = torch.export.export(Scan(), (xs,), dynamic_shapes={"xs": {0: Dim.DYNAMIC}})
            longer = torch.arange(1, 2 * n + 1, dtype=torch.float32)
            exported = ep.module()(longer)
    finally:
        torch.compiler.reset()
    return {
        "switch: index 0..3 picks": [
            "cos" if torch.equal(p, x.cos()) else "sin" if torch.equal(p, x.sin()) else "zeros"
            for p in picked
        ],
        "scan: running sums": sums.tolist(),
        "scan: final carry": carry.item(),
        "scan equals cumsum": torch.equal(sums, xs.cumsum(0)),
        "map: output shape": tuple(mapped.shape),
        "associative_scan: running products": products.tolist(),
        "associative_scan equals cumprod": torch.equal(products, xs.cumprod(0)),
        "scan nodes in the exported graph": sum(
            node.op == "call_function" and str(node.target) == "scan" for node in ep.graph.nodes
        ),
        "exported scan on twice the length": torch.equal(exported, longer.cumsum(0)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(other_operators())
