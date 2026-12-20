"""torch.cond in eager mode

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


def cond_eager(shift: float = 0.5, n: int = 6) -> dict[str, Any]:
    """Call torch.cond directly: it picks a branch from a tensor predicate."""
    x = torch.linspace(-1, 1, n) + shift
    try:
        out = torch.cond(x.sum() > 0, _cos, _sin, (x,))
        # A Python bool predicate is an ordinary `if`: only one branch is ever
        # looked at, which is also why export would bake that branch in.
        python_pred = torch.cond(n > 4, _cos, _sin, (x,))

        # Gradients flow through whichever branch ran.
        w = x.clone().requires_grad_()
        torch.cond(w.sum() > 0, lambda t: (t**2).sum(), lambda t: t.sum(), (w,)).backward()

        def wrong_dtype() -> torch.Tensor:
            # With a tensor predicate the call is traced, so both branches are
            # checked even though only one runs.
            return torch.cond(x.sum() > -1e9, _cos, lambda t: t.long(), (x,))

        mismatch = _outcome(wrong_dtype)
    finally:
        # An eager cond with a tensor predicate is compiled by Dynamo behind the
        # scenes; resetting drops that cached code again.
        torch.compiler.reset()
    took_true = bool(x.sum() > 0)
    return {
        "x.sum()": x.sum().item(),
        "branch taken": "true_fn (cos)" if took_true else "false_fn (sin)",
        "result matches that branch": torch.equal(out, x.cos() if took_true else x.sin()),
        "Python bool predicate": torch.equal(python_pred, x.cos() if n > 4 else x.sin()),
        "gradient": w.grad.tolist(),
        "gradient is 2x (true branch) or 1 (false branch)": torch.equal(
            w.grad, 2 * x if took_true else torch.ones(n)
        ),
        "branch that never runs returns another dtype": mismatch,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(cond_eager())
