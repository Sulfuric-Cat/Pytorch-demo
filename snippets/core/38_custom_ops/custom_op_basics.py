"""custom_op: a function becomes an operator

From torch-tour core/38, Custom operators and `__torch_function__`. Runs on its own; needs torch.

Generated from src/torch_tour/core/t38_custom_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import os
import warnings
from typing import Any

import torch
from torch import Tensor, nn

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


def custom_op_basics(scale: float = 2.0) -> dict[str, Any]:
    """Wrap a function, read the schema torch inferred, then add fake and autograd support.

    Until register_fake and register_autograd are called, the operator runs but
    cannot be traced or differentiated; the real errors show what is missing.
    """
    ns = _namespace("basics")

    # The type annotations are required: they become the operator's schema.
    # mutates_args=() promises that no input is written to.
    @torch.library.custom_op(f"{ns}::scaled_sin", mutates_args=())
    def scaled_sin(x: Tensor, scale: float = 1.0) -> Tensor:
        # .numpy() would also be allowed here: torch never looks inside.
        return x.sin() * scale

    x = torch.linspace(-2, 2, 5, requires_grad=True)
    out = scaled_sin(x, scale)
    before: dict[str, str] = {}
    try:
        out.sum().backward()
        before["backward"] = "ran"
    except RuntimeError as err:
        before["backward"] = _error(err)

    class Uses(nn.Module):
        def forward(self, t: Tensor) -> Tensor:
            return scaled_sin(t, scale)

    try:
        with _quiet():
            torch.export.export(Uses(), (x.detach(),))
        before["torch.export"] = "exported"
    except RuntimeError as err:
        before["torch.export"] = _error(err)

    # The fake implementation says what the output looks like (shape, dtype,
    # device) without computing it. Compilers and export call it on fake tensors.
    @scaled_sin.register_fake
    def _(x: Tensor, scale: float = 1.0) -> Tensor:
        return torch.empty_like(x)

    # setup_context runs after the forward and saves what backward needs.
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
        t, s = inputs
        ctx.save_for_backward(t)
        ctx.scale = s

    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:
        (t,) = ctx.saved_tensors
        # One gradient per input; None for the non-tensor scale.
        return grad * t.cos() * ctx.scale, None

    scaled_sin.register_autograd(backward, setup_context=setup_context)

    x.grad = None
    scaled_sin(x, scale).sum().backward()
    with _quiet():
        program = torch.export.export(Uses(), (x.detach(),))
    double = x.detach().double().requires_grad_()
    return {
        "qualified name": f"{ns}::scaled_sin",
        "inferred schema": str(getattr(torch.ops, ns).scaled_sin.default._schema),
        "type of the decorated function": type(scaled_sin).__name__,
        "output equals x.sin() * scale": torch.allclose(out, x.sin() * scale),
        "before registrations": before,
        "after: grad equals scale * cos(x)": torch.allclose(x.grad, scale * x.detach().cos()),
        "after: gradcheck": torch.autograd.gradcheck(lambda t: scaled_sin(t, scale), (double,)),
        "after: exported operators": [
            str(n.target) for n in program.graph.nodes if n.op == "call_function"
        ],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(custom_op_basics())
