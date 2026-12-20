"""Graph breaks and how to remove them

From torch-tour core/32, torch.compile. Runs on its own; needs torch.

Generated from src/torch_tour/core/t32_compile.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import os
import warnings
from typing import Any

import torch
import torch._dynamo
import torch._inductor


def _first_lines(err: BaseException, lines: int = 6, width: int = 200, sep: str = "\n") -> str:
    """The start of a real error message, short enough to read in a table."""
    kept = [line[:width] for line in str(err).strip().splitlines() if line.strip()][:lines]
    return f"{type(err).__name__}: " + sep.join(kept)


def graph_breaks() -> dict[str, Any]:
    """Find graph breaks with torch._dynamo.explain, then rewrite the code so none remain."""

    def branch_on_data(x: torch.Tensor) -> torch.Tensor:
        # The branch depends on tensor *values*, which a trace cannot know.
        if x.sum() > 0:
            return x.cos()
        return x.sin()

    def with_cond(x: torch.Tensor) -> torch.Tensor:
        # torch.cond puts both branches into the graph (see core/34).
        return torch.cond(x.sum() > 0, lambda t: t.cos(), lambda t: t.sin(), (x,))

    def with_where(x: torch.Tensor) -> torch.Tensor:
        # Computing both sides and selecting is the simplest fix when both are cheap.
        return torch.where(x.sum() > 0, x.cos(), x.sin())

    def python_side_effect(x: torch.Tensor) -> torch.Tensor:
        y = torch.sin(x)
        os.getpid()  # an opaque C call in the middle of tensor code
        return torch.cos(y)

    def side_effect_moved(x: torch.Tensor) -> torch.Tensor:
        os.getpid()
        return torch.cos(torch.sin(x))

    x = torch.linspace(-1, 2, 6)
    rows = []
    cases = (branch_on_data, with_cond, with_where, python_side_effect, side_effect_moved)
    try:
        for fn in cases:
            # explain() compiles with a recording backend and reports what happened.
            # Dynamo also warns once about the untraceable call; the table says the same.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                report = torch._dynamo.explain(fn)(x)
            reasons = [str(r.reason).strip().splitlines()[0] for r in report.break_reasons]
            rows.append(
                {
                    "function": fn.__name__,
                    "graphs": report.graph_count,
                    "graph breaks": report.graph_break_count,
                    "ops captured": report.op_count,
                    "first break reason": reasons[0] if reasons else "",
                }
            )
            torch.compiler.reset()
        # fullgraph=True turns a graph break into an error with advice.
        try:
            torch.compile(branch_on_data, backend="eager", fullgraph=True)(x)
            error = "no error"
        except Exception as err:
            error = _first_lines(err, lines=3)
    finally:
        torch.compiler.reset()
    return {"explain": rows, "fullgraph=True error": error}


if __name__ == "__main__":
    from pprint import pprint

    pprint(graph_breaks())
