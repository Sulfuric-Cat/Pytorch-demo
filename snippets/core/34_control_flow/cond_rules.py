"""Rules for the branch functions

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


def _quiet() -> contextlib.ExitStack:
    """Silence stdout, stderr and warnings: failed traces print the partial graph."""
    stack = contextlib.ExitStack()
    sink = io.StringIO()
    stack.enter_context(contextlib.redirect_stdout(sink))
    stack.enter_context(contextlib.redirect_stderr(sink))
    stack.enter_context(warnings.catch_warnings())
    warnings.simplefilter("ignore")
    return stack


def _explanation(err: BaseException, width: int = 230) -> str:
    """The informative line of a real error from the tracing stack.

    These errors are wrapped several times. The line that names the violated
    rule starts with "Explanation:" or is quoted inside a RuntimeError(...).
    """
    text = str(err)
    for marker in ('got RuntimeError("', "got RuntimeError('"):
        if marker in text:
            inner = text.split(marker, 1)[1]
            return inner.split('")', 1)[0].split("')", 1)[0].replace("\\n", " ")[:width]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for i, line in enumerate(lines):
        if line.startswith("Explanation:"):
            # The first line names the problem, the Explanation says what the rule is.
            return f"{lines[i - 1]}. {line.removeprefix('Explanation: ')}"[:width]
    if lines and lines[0].endswith(":") and len(lines) > 1:
        return f"{lines[0]} {lines[1]}"[:width]
    return lines[0][:width] if lines else type(err).__name__


def _outcome(fn: Callable[[], Any]) -> str:
    try:
        with _quiet():
            result = fn()
    except Exception as err:
        return f"{type(err).__name__}: {_explanation(err)}"
    if isinstance(result, torch.Tensor):
        return f"ok, tensor of shape {tuple(result.shape)}"
    return f"ok, {result}"


def _cos(t: torch.Tensor) -> torch.Tensor:
    return t.cos()


def _sin(t: torch.Tensor) -> torch.Tensor:
    return t.sin()


def cond_rules() -> list[dict[str, str]]:
    """Break each rule in turn and show the error torch.cond raises."""
    x = torch.linspace(-1, 2, 6)
    log: list[int] = []
    scale = torch.tensor(3.0)

    def mutates(t: torch.Tensor) -> torch.Tensor:
        t.add_(1)
        return t.cos()

    def appends(t: torch.Tensor) -> torch.Tensor:
        log.append(1)
        return t.cos()

    cases: list[tuple[str, str, Callable, Callable]] = [
        ("same structure", "tensor vs tuple of two", _cos, lambda t: (t.sin(), t.cos())),
        ("same dtype", "float32 vs int64", _cos, lambda t: t.long()),
        ("tensor or int/bool outputs", "returns a float", lambda t: 1.0, lambda t: 2.0),
        ("no input mutation", "t.add_(1) inside a branch", mutates, _sin),
        ("no side effects", "appends to an outer list", appends, _sin),
        ("no aliasing of inputs", "returns its input", lambda t: t, _sin),
        # Allowed: closures become explicit inputs of the branch subgraphs.
        ("closures are fine", "uses an outer tensor", lambda t: t * scale, _sin),
        # Allowed: shapes may differ; the result then has an unknown size.
        ("shapes may differ", "6 elements vs 2", _cos, lambda t: t[:2].sin()),
    ]
    rows = []
    try:
        for rule, what, true_fn, false_fn in cases:
            # true_fn/false_fn are bound as defaults so each lambda keeps its own pair.
            def call(tf: Callable = true_fn, ff: Callable = false_fn) -> torch.Tensor:
                return torch.cond(x.sum() > 0, tf, ff, (x.clone(),))

            rows.append({"rule": rule, "this case": what, "outcome": _outcome(call)})
    finally:
        torch.compiler.reset()
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(cond_rules())
