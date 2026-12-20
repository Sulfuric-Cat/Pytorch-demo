"""Data-dependent errors and torch._check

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
from torch.fx.experimental.symbolic_shapes import guard_or_false


def _quiet() -> contextlib.ExitStack:
    """Silence stdout, stderr and warnings: failed traces print the partial graph."""
    stack = contextlib.ExitStack()
    sink = io.StringIO()
    stack.enter_context(contextlib.redirect_stdout(sink))
    stack.enter_context(contextlib.redirect_stderr(sink))
    stack.enter_context(warnings.catch_warnings())
    warnings.simplefilter("ignore")
    return stack


def data_dependent(threshold: int = 4) -> dict[str, Any]:
    """A value read from a tensor has no hint, so branching on it cannot be traced.

    The fixes the docs recommend: remove the branch, state a fact with
    torch._check, or choose a default with guard_or_false.
    """

    class Branches(nn.Module):
        def forward(self, x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
            k = n.item()
            if k > threshold:
                return x * 2
            return x + 3

    class Checked(nn.Module):
        def forward(self, x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
            k = n.item()
            # "I know this always holds": the tracer may now assume it, and the
            # exported program asserts it at run time.
            torch._check(k > threshold)
            if k > threshold:
                return x * 2
            return x + 3

    class Defaulted(nn.Module):
        def forward(self, x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
            k = n.item()
            # "If you cannot tell, take the general path": no error, no assert.
            if guard_or_false(k == 0):
                return torch.zeros_like(x)
            return x * k

    x, n = torch.ones(3), torch.tensor(threshold + 1)
    with _quiet():
        try:
            torch.export.export(Branches(), (x, n))
            refused = "exported"
        except Exception as err:
            refused = f"{type(err).__name__}: {str(err).splitlines()[0]}"
        checked = torch.export.export(Checked(), (x, n))
        defaulted = torch.export.export(Defaulted(), (x, n))
    module = checked.module()
    try:
        module(x, torch.tensor(threshold))
        violated = "ran"
    except RuntimeError as err:
        violated = f"RuntimeError: {err}"
    return {
        "if on n.item()": refused,
        "with torch._check: range of u0": {
            str(k): str(v) for k, v in checked.range_constraints.items()
        },
        "with torch._check: operators": [
            str(node.target).removeprefix("aten.")
            for node in checked.graph.nodes
            if node.op == "call_function"
        ],
        "checked program, n above the threshold": module(x, torch.tensor(threshold + 5)).tolist(),
        "checked program, n at the threshold": violated,
        "with guard_or_false: operators": [
            str(node.target).removeprefix("aten.")
            for node in defaulted.graph.nodes
            if node.op == "call_function"
        ],
        "guard_or_false program, n = 4": defaulted.module()(x, torch.tensor(4)).tolist(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(data_dependent())
