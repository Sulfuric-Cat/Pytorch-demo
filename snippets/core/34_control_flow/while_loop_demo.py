"""torch.while_loop: a loop whose length depends on data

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


def _count_positive(i: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    return i.sum() > 0


def _halve_count_double_value(
    i: torch.Tensor, value: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return i - 1, value * 2


class _Doubler(nn.Module):
    def forward(self, i: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.while_loop(_count_positive, _halve_count_double_value, (i, value))


def while_loop_demo(iterations: int = 3, exported_iterations: int = 10) -> dict[str, Any]:
    """Double a tensor `iterations` times, where the count is a tensor value.

    torch.while_loop is a prototype. It is documented on the "Control Flow
    Operators" pages of the 2.15 docs, not in the torch reference section that
    lists torch.cond.
    """
    value = torch.ones(3)
    try:
        with _quiet():
            _, eager = torch.while_loop(
                _count_positive, _halve_count_double_value, (torch.tensor([iterations]), value)
            )
            # Exported once with a count of 3, then run with another count: a
            # plain Python loop would have been unrolled three times for good.
            ep = torch.export.export(_Doubler(), (torch.tensor([3]), value))
            _, later = ep.module()(torch.tensor([exported_iterations]), value)

            def grows() -> Any:
                return torch.while_loop(
                    _count_positive,
                    lambda i, v: (i - 1, torch.cat([v, v])),
                    (torch.tensor([2]), value),
                )

            growing = _outcome(grows)
    finally:
        torch.compiler.reset()
    return {
        f"eager, {iterations} iterations": eager.tolist(),
        "subgraphs of the exported program": [name for name, _ in ep.graph_module.named_children()],
        "top-level graph": ep.graph_module.code.strip(),
        f"exported with 3, run with {exported_iterations}": later.tolist(),
        "equals 2 ** iterations": bool((later == 2.0**exported_iterations).all()),
        # Carried values must keep their shape and dtype from one iteration to the next.
        "body that changes a shape": growing,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(while_loop_demo())
