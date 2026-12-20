"""Constraining an unknown number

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


def _quiet() -> contextlib.ExitStack:
    """Silence stdout, stderr and warnings: failed traces print the partial graph."""
    stack = contextlib.ExitStack()
    sink = io.StringIO()
    stack.enter_context(contextlib.redirect_stdout(sink))
    stack.enter_context(contextlib.redirect_stderr(sink))
    stack.enter_context(warnings.catch_warnings())
    warnings.simplefilter("ignore")
    return stack


def constrain_ranges(upper: int = 10) -> dict[str, Any]:
    """sym_constrain_range, sym_constrain_range_for_size, torch._check and sym_fresh_size.

    torch._check_is_size also exists, but 2.15 deprecates it with a FutureWarning
    in favor of `torch._check(k >= 0)`, so it is not used here.
    """

    def export_ranges(body: Callable[[Any], None]) -> dict[str, str]:
        class Reads(nn.Module):
            def forward(self, n: torch.Tensor) -> torch.Tensor:
                k = n.item()
                body(k)
                return torch.ones(3) * k

        with _quiet():
            ep = torch.export.export(Reads(), (torch.tensor(5),))
        return {str(k): str(v) for k, v in ep.range_constraints.items()}

    class Fresh(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # A new symbol with the same run-time value but no history: it
            # forgets what the tracer knew about x.shape[0].
            k = torch.sym_fresh_size(x.shape[0])
            return x[:k]

    with _quiet():
        fresh = torch.export.export(Fresh(), (torch.ones(6),), dynamic_shapes=({0: Dim.DYNAMIC},))

    def eager(fn: Callable[[], Any]) -> str:
        try:
            fn()
            return "passes"
        except RuntimeError as err:
            return f"RuntimeError: {str(err).split(' (Could this')[0]}"

    return {
        # On plain ints these are immediate range checks.
        "eager": {
            "sym_constrain_range(5, min=1, max=10)": eager(
                lambda: torch.sym_constrain_range(5, min=1, max=10)
            ),
            "sym_constrain_range(50, min=1, max=10)": eager(
                lambda: torch.sym_constrain_range(50, min=1, max=10)
            ),
            "sym_constrain_range_for_size(-1)": eager(
                lambda: torch.sym_constrain_range_for_size(-1)
            ),
            "_check(False, lambda: 'my message')": eager(
                lambda: torch._check(False, lambda: "my message")
            ),
            "sym_fresh_size(4)": str(torch.sym_fresh_size(4)),
        },
        # While tracing they narrow the range of the symbol, and the range
        # becomes a runtime assert in the exported program.
        "range of k = n.item() in an exported program": {
            "nothing": export_ranges(lambda k: None),
            f"sym_constrain_range(k, min=1, max={upper})": export_ranges(
                lambda k: torch.sym_constrain_range(k, min=1, max=upper)
            ),
            f"sym_constrain_range_for_size(k, max={upper})": export_ranges(
                lambda k: torch.sym_constrain_range_for_size(k, max=upper)
            ),
            "_check(k >= 0)": export_ranges(lambda k: torch._check(k >= 0)),
        },
        # s.. is the declared input size, u.. are symbols without a hint: the
        # fresh one and the length of the slice taken with it.
        "symbols after sym_fresh_size(x.shape[0]) in export": sorted(
            str(k) for k in fresh.range_constraints
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(constrain_ranges())
