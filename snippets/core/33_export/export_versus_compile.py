"""torch.export or torch.compile?

From torch-tour core/33, torch.export. Runs on its own; needs torch.

Generated from src/torch_tour/core/t33_export.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import warnings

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


def export_versus_compile() -> list[dict[str, str]]:
    """The same function under both, where it contains something untraceable."""

    class Mixed(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = torch.sin(x)
            if y.sum() > 0:  # data-dependent: cannot be captured in one graph
                y = y * 2
            return torch.cos(y)

    x = torch.ones(3)
    try:
        report = torch._dynamo.explain(Mixed())(x)
        compiled = f"runs: {report.graph_count} graphs joined by Python"
    finally:
        torch.compiler.reset()
    try:
        with _quiet():
            torch.export.export(Mixed(), (x,))
        exported = "exported"
    except Exception as err:
        exported = f"refuses: {type(err).__name__}"
    return [
        {
            "question": "When does tracing happen?",
            "torch.compile": "at the first call, and again when a guard fails",
            "torch.export": "once, ahead of time, from example inputs",
        },
        {
            "question": "Untraceable code (this module)",
            "torch.compile": compiled,
            "torch.export": exported,
        },
        {
            "question": "What do you get?",
            "torch.compile": "the same callable, faster; needs the Python source",
            "torch.export": "an ExportedProgram: a graph and weights, savable as .pt2",
        },
        {
            "question": "Who consumes it?",
            "torch.compile": "a backend in this process (inductor by default)",
            "torch.export": "ExecuTorch, torch.onnx.export, AOTInductor (core/36, core/37)",
        },
        {
            "question": "Shapes",
            "torch.compile": "specialize, then recompile more generally",
            "torch.export": "static unless declared with dynamic_shapes",
        },
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(export_versus_compile())
