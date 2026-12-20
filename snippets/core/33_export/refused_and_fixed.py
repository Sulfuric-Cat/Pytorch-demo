"""What export refuses, torch.cond, and draft_export

From torch-tour core/33, torch.export. Runs on its own; needs torch.

Generated from src/torch_tour/core/t33_export.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import warnings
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


def refused_and_fixed() -> dict[str, Any]:
    """Data-dependent control flow: the real error, the fix, and the diagnostic tool."""

    class Branchy(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.sum() > 0:
                return x.cos()
            return x.sin()

    class WithCond(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.cond(x.sum() > 0, lambda t: t.cos(), lambda t: t.sin(), (x,))

    positive, negative = torch.ones(3), -torch.ones(3)
    try:
        # torch.compile would break the graph here and carry on in Python.
        # export has no Python to fall back to, so it must refuse.
        with _quiet():
            torch.export.export(Branchy(), (positive,))
        refusal = "exported"
    except Exception as err:
        refusal = _error(err, lines=1, width=200)

    fixed = torch.export.export(WithCond(), (positive,))
    runnable = fixed.module()

    # draft_export always returns a program: it follows the path the example
    # takes, inserts runtime asserts for what it assumed, and reports the issues.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        saved = os.environ.get("TORCH_TRACE")
        # draft_export writes a trace log for the tlparse tool into the folder
        # named by TORCH_TRACE (the system temp folder by default).
        os.environ["TORCH_TRACE"] = folder
        try:
            with _quiet():
                draft = torch.export.draft_export(Branchy(), (positive,))
        finally:
            if saved is None:
                del os.environ["TORCH_TRACE"]
            else:
                os.environ["TORCH_TRACE"] = saved
    report = draft._report
    draft_module = draft.module()
    try:
        draft_module(negative)
        other_branch = "ran"
    except Exception as err:
        other_branch = _error(err, lines=1, width=160)
    return {
        "export of an if on tensor data": refusal,
        "with torch.cond: submodules in the graph": [
            name for name, _ in fixed.graph_module.named_children()
        ],
        "cond program follows the data": bool(
            torch.equal(runnable(positive), positive.cos())
            and torch.equal(runnable(negative), negative.sin())
        ),
        "draft_export: report.successful()": report.successful(),
        "draft_export: failures": [str(f.failure_type) for f in report.failures],
        "draft program on the example input": torch.equal(draft_module(positive), positive.cos()),
        "draft program on the other branch": other_branch,
        "draft operators": ", ".join(_op_counts(draft)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(refused_and_fixed())
