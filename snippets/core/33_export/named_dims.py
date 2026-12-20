"""Dynamic shapes with named Dims

From torch-tour core/33, torch.export. Runs on its own; needs torch.

Generated from src/torch_tour/core/t33_export.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.export import Dim


def _error(err: BaseException, lines: int = 4, width: int = 240) -> str:
    """The start of a real error message, without the generic advice that follows."""
    kept = [
        line[:width]
        for line in str(err).strip().splitlines()
        if line.strip() and not line.startswith("The error above occurred")
    ][:lines]
    return f"{type(err).__name__}: " + "\n".join(kept)


def _input_shapes(ep: torch.export.ExportedProgram) -> dict[str, str]:
    """Shapes of the user inputs as export recorded them, symbols included."""
    user = set(ep.graph_signature.user_inputs)
    return {
        node.name: str(tuple(node.meta["val"].shape))
        for node in ep.graph.nodes
        if node.op == "placeholder" and node.name in user
    }


class _Paired(nn.Module):
    """Two inputs whose first dimensions are related: y has twice as many rows as x."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 3)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + y.reshape(x.shape[0], 2, 3).sum(1)


def named_dims(low: int = 2, high: int = 64) -> dict[str, Any]:
    """Declare a batch dimension with a range, and a second one derived from it."""
    torch.manual_seed(0)
    model = _Paired()
    x, y = torch.randn(5, 4), torch.randn(10, 3)

    static = torch.export.export(model, (x, y))
    batch = Dim("batch", min=low, max=high)
    # A derived dim (a linear expression of another Dim) states the relation
    # between the inputs, so export can verify it and enforce it at run time.
    ep = torch.export.export(model, (x, y), dynamic_shapes={"x": {0: batch}, "y": {0: 2 * batch}})

    def attempt(program: torch.export.ExportedProgram, rows: int, other: int) -> str:
        try:
            out = program.module()(torch.randn(rows, 4), torch.randn(other, 3))
            return f"ok, output {tuple(out.shape)}"
        except Exception as err:
            return _error(err, lines=1)

    # dims() creates several Dims at once, sharing the same bounds.
    rows, cols = torch.export.dims("rows", "cols", min=1, max=100)
    return {
        "static input shapes": _input_shapes(static),
        "dynamic input shapes": _input_shapes(ep),
        "range_constraints": {str(k): str(v) for k, v in ep.range_constraints.items()},
        "calls": {
            "static program, batch 7": attempt(static, 7, 14),
            "dynamic program, batch 7": attempt(ep, 7, 14),
            "y is not 2 * batch": attempt(ep, 7, 13),
            f"batch {high + 1}, above max": attempt(ep, high + 1, 2 * (high + 1)),
            f"batch {low - 1}, below min": attempt(ep, low - 1, 2 * (low - 1)),
        },
        "torch.export.dims('rows', 'cols', min=1, max=100)": f"{rows!r}, {cols!r}",
        "a derived dim": repr(2 * rows + 1),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(named_dims())
