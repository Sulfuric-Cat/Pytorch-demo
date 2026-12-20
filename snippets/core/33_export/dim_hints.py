"""Dim hints and the errors of a wrong promise

From torch-tour core/33, torch.export. Runs on its own; needs torch.

Generated from src/torch_tour/core/t33_export.py by tools/snippets.py. Edit that file, not this one.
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
    """Silence stdout and stderr: export logs warnings and prints graphs on failure."""
    stack = contextlib.ExitStack()
    sink = io.StringIO()
    stack.enter_context(contextlib.redirect_stdout(sink))
    stack.enter_context(contextlib.redirect_stderr(sink))
    stack.enter_context(warnings.catch_warnings())
    warnings.simplefilter("ignore")
    return stack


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


def dim_hints() -> dict[str, Any]:
    """Dim.AUTO, Dim.DYNAMIC and Dim.STATIC, and what happens when the code disagrees."""

    class Concat(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.cat([x, y], 0).sum(1)

    class Specializes(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Branching on a size pins that size to the example's value.
            return x.reshape(2, -1) if x.shape[0] == 4 else x

    class Adds(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x + y

    def try_export(module: nn.Module, args: tuple, shapes: Any) -> str:
        try:
            with _quiet():
                ep = torch.export.export(module, args, dynamic_shapes=shapes)
            return str(_input_shapes(ep))
        except Exception as err:
            return _error(err, lines=4)

    a, b = torch.randn(3, 4), torch.randn(5, 4)
    hints = {}
    for name in ("AUTO", "DYNAMIC", "STATIC"):
        hint = getattr(Dim, name)
        # With a hint export works the relations out itself: here it finds that
        # the second dimensions of x and y must be equal and gives them one symbol.
        hints[f"Dim.{name} on every dimension"] = try_export(
            Concat(), (a, b), {"x": (hint, hint), "y": (hint, hint)}
        )
    four = (torch.randn(4, 3),)
    wrong = {
        # AUTO means "dynamic if possible": a specialized dimension is accepted.
        "code specializes, Dim.AUTO": try_export(
            Specializes(), four, {"x": (Dim.AUTO, Dim.STATIC)}
        ),
        # DYNAMIC and a named Dim are promises; breaking one is an error.
        "code specializes, Dim.DYNAMIC": try_export(
            Specializes(), four, {"x": (Dim.DYNAMIC, Dim.STATIC)}
        ),
        "code specializes, Dim('n')": try_export(Specializes(), four, {"x": {0: Dim("n")}}),
        # Two independent named Dims on tensors that are added: they must be equal,
        # and the message suggests the fix.
        "x + y with unrelated Dims": try_export(
            Adds(), (a, a.clone()), {"x": {0: Dim("n")}, "y": {0: Dim("m")}}
        ),
    }
    return {"hints": hints, "broken promises": wrong}


if __name__ == "__main__":
    from pprint import pprint

    pprint(dim_hints())
