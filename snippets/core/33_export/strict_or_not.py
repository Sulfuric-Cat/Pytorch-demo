"""Strict and non-strict tracing

From torch-tour core/33, torch.export. Runs on its own; needs torch.

Generated from src/torch_tour/core/t33_export.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import warnings
import zlib
from collections import Counter
from typing import Any

import torch
from torch import nn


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


def _target(target: Any) -> str:
    text = str(target)
    return getattr(target, "__name__", text) if text.startswith("<") else text


def _op_counts(ep: torch.export.ExportedProgram) -> dict[str, int]:
    counts = Counter(_target(node.target) for node in ep.graph.nodes if node.op == "call_function")
    return dict(counts.most_common())


def strict_or_not() -> list[dict[str, Any]]:
    """Export the same modules with strict=False (the default) and strict=True.

    Non-strict runs the real Python interpreter on fake tensors. Strict analyses
    the bytecode with TorchDynamo first, which rejects Python it cannot follow.
    """

    class CallsCLibrary(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # An opaque C function. Non-strict simply runs it and bakes in the
            # number; Dynamo cannot look inside and refuses.
            return x * (zlib.crc32(b"abc") % 5 + 1)

    class CountsCalls(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Runs once, during tracing: the graph adds the constant 1 forever.
            # Export then restores the attribute, so the module still says 0.
            self.calls += 1
            return x + self.calls

    class UsesGenerator(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return sum(x * i for i in range(3))

    x = torch.ones(2)
    rows = []
    for cls in (CallsCLibrary, CountsCalls, UsesGenerator):
        for strict in (False, True):
            module = cls()
            try:
                with _quiet():
                    ep = torch.export.export(module, (x,), strict=strict)
                outcome = "exported"
                ops = ", ".join(_op_counts(ep))
                # Whatever Python computed during tracing is a constant in the
                # graph: calling the program twice does not count twice.
                first, second = ep.module()(x), ep.module()(x)
                result = f"{first.tolist()} then {second.tolist()}"
            except Exception as err:
                outcome, ops, result = _error(err, lines=1, width=70), "", ""
            rows.append(
                {
                    "module": cls.__name__,
                    "strict": strict,
                    "outcome": outcome,
                    "operators": ops,
                    "two calls return": result,
                    "self.calls after export": getattr(module, "calls", ""),
                }
            )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(strict_or_not())
