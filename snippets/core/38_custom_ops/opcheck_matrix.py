"""opcheck: a correct operator and four subtly wrong ones

From torch-tour core/38, Custom operators and `__torch_function__`. Runs on its own; needs torch.

Generated from src/torch_tour/core/t38_custom_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import os
import re
import warnings
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

# Operators live in one process-wide registry and cannot be redefined. Every
# demo run therefore uses a fresh namespace, so running a notebook cell twice
# defines new operators instead of failing with "already registered".
_RUN = itertools.count()


def _namespace(tag: str) -> str:
    return f"tour_{tag}_{os.getpid()}_{next(_RUN)}"


def _error(err: BaseException, width: int = 220) -> str:
    lines = [line for line in str(err).strip().splitlines() if line.strip()]
    first = lines[0] if lines else ""
    return f"{type(err).__name__}: {first[:width]}"


@contextlib.contextmanager
def _quiet() -> Any:
    """Silence warnings and printed output; tracing failures print whole graphs."""
    sink = io.StringIO()
    with (
        contextlib.redirect_stdout(sink),
        contextlib.redirect_stderr(sink),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        yield sink


_TESTS = (
    "test_schema",
    "test_autograd_registration",
    "test_faketensor",
    "test_aot_dispatch_dynamic",
)


def _gradcheck(op: Callable[..., Tensor], x: Tensor) -> str:
    try:
        torch.autograd.gradcheck(op, (x,))
        return "SUCCESS"
    except Exception as err:
        return _error(err, 400)


def opcheck_matrix(size: int = 4) -> dict[str, Any]:
    """Run torch.library.opcheck on five operators, plus gradcheck for the gradient math.

    Each wrong operator works in a plain call; only a check notices the mistake.
    """
    ns = _namespace("opcheck")
    ops: dict[str, Any] = {}

    def setup(ctx: Any, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        ctx.save_for_backward(inputs[0])

    @torch.library.custom_op(f"{ns}::good", mutates_args=())
    def good(x: Tensor) -> Tensor:
        return x.sin()

    good.register_fake(lambda x: torch.empty_like(x))
    good.register_autograd(lambda ctx, g: g * ctx.saved_tensors[0].cos(), setup_context=setup)
    ops["correct"] = good

    # Writes to x but declares mutates_args=(): compilers may then reorder or
    # drop the write. (opcheck finds a write by its effect: x.mul_(1.0) would
    # go unnoticed.)
    @torch.library.custom_op(f"{ns}::sneaky_mutation", mutates_args=())
    def sneaky(x: Tensor) -> Tensor:
        x.add_(1.0)
        return x.sin()

    sneaky.register_fake(lambda x: torch.empty_like(x))
    sneaky.register_autograd(lambda ctx, g: g * ctx.saved_tensors[0].cos(), setup_context=setup)
    ops["undeclared mutation"] = sneaky

    # The fake always promises float32; the real kernel follows the input
    # dtype (float64 in this check).
    @torch.library.custom_op(f"{ns}::wrong_fake", mutates_args=())
    def wrong_fake(x: Tensor) -> Tensor:
        return x.sin()

    wrong_fake.register_fake(lambda x: torch.empty_like(x, dtype=torch.float32))
    wrong_fake.register_autograd(lambda ctx, g: g * ctx.saved_tensors[0].cos(), setup_context=setup)
    ops["fake returns wrong dtype"] = wrong_fake

    # Custom operators must return new tensors; a view of an input breaks the
    # aliasing assumptions every tracer makes.
    @torch.library.custom_op(f"{ns}::returns_view", mutates_args=())
    def returns_view(x: Tensor) -> Tensor:
        return x.view(-1)

    returns_view.register_fake(lambda x: x.new_empty(x.numel()))
    ops["output is a view of the input"] = returns_view

    # opcheck tests that autograd is registered correctly, not that the
    # formula is right: d/dx sin(x) is cos(x), not sin(x).
    @torch.library.custom_op(f"{ns}::wrong_gradient", mutates_args=())
    def wrong_grad(x: Tensor) -> Tensor:
        return x.sin()

    wrong_grad.register_fake(lambda x: torch.empty_like(x))
    wrong_grad.register_autograd(lambda ctx, g: g * ctx.saved_tensors[0].sin(), setup_context=setup)
    ops["wrong gradient formula"] = wrong_grad

    generator = torch.Generator().manual_seed(0)
    matrix: dict[str, dict[str, str]] = {}
    messages: dict[str, dict[str, str]] = {}
    for label, op in ops.items():
        # gradcheck compares with finite differences, which needs float64.
        x = torch.randn(size, generator=generator, dtype=torch.float64, requires_grad=True)
        with _quiet():
            report = torch.library.opcheck(op, (x,), raise_exception=False)
            report["gradcheck"] = _gradcheck(op, x)
        matrix[label] = {}
        for test in (*_TESTS, "gradcheck"):
            outcome = report.get(test, "not run")
            verdict = "pass" if outcome == "SUCCESS" else "n/a" if outcome == "not run" else "fail"
            matrix[label][test] = verdict
            if verdict == "fail":
                text = outcome if isinstance(outcome, str) else _error(outcome, 400)
                # Drop the module path the custom-op error message includes.
                text = re.sub(r" \(with implementation in <module [^>]*>\)", "", text)[:200]
                messages.setdefault(label, {})[test] = text
    return {"verdicts": matrix, "first failure message per check": messages}


if __name__ == "__main__":
    from pprint import pprint

    pprint(opcheck_matrix())
