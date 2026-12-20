"""Inside torch.export and torch.compile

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


def _running_max(x: Tensor) -> Tensor:
    """Plain Python on the values: opaque to every tracer."""
    values = list(itertools.accumulate(x.tolist(), max))
    return torch.tensor(values, dtype=x.dtype, device=x.device)


def in_export_and_compile(n: int = 6) -> dict[str, Any]:
    """The same Python code called directly and wrapped in a custom operator."""
    ns = _namespace("trace")

    @torch.library.custom_op(f"{ns}::running_max", mutates_args=())
    def running_max(x: Tensor) -> Tensor:
        return _running_max(x)

    running_max.register_fake(lambda x: torch.empty_like(x))

    # A data-dependent output size: the fake implementation cannot know it, so
    # it asks get_ctx() for a new symbolic size.
    @torch.library.custom_op(f"{ns}::positives", mutates_args=())
    def positives(x: Tensor) -> Tensor:
        return x[x > 0].clone()

    @positives.register_fake
    def _(x: Tensor) -> Tensor:
        size = torch.library.get_ctx().new_dynamic_size()
        return x.new_empty(size)

    class Plain(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return _running_max(x * 2) + 1

    class Wrapped(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return running_max(x * 2) + 1

    class CountsPositives(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return positives(x).sum()

    x = torch.randn(n, generator=torch.Generator().manual_seed(0))
    rows = []
    try:
        for cls in (Plain, Wrapped):
            with _quiet():
                explained = torch._dynamo.explain(cls())(x)
            try:
                with _quiet():
                    ep = torch.export.export(cls(), (x,))
                exported = ", ".join(
                    str(node.target) for node in ep.graph.nodes if node.op == "call_function"
                )
            except Exception as err:
                exported = _error(err, 120)
            try:
                with _quiet():
                    compiled = torch.compile(cls(), backend="eager", fullgraph=True)
                    same = torch.allclose(compiled(x), cls()(x))
                fullgraph = f"compiled, equals eager: {same}"
            except Exception as err:
                fullgraph = _error(err, 120)
            finally:
                torch.compiler.reset()
            rows.append(
                {
                    "module": cls.__name__,
                    "torch.compile graphs": explained.graph_count,
                    "graph breaks": explained.graph_break_count,
                    "fullgraph=True": fullgraph,
                    "torch.export": exported,
                }
            )
    finally:
        torch.compiler.reset()
    with _quiet():
        program = torch.export.export(CountsPositives(), (x,))
    return {
        "same code, called directly and as an operator": rows,
        "dynamic output size: operators": [
            str(node.target) for node in program.graph.nodes if node.op == "call_function"
        ],
        # u0 is an unbacked symbol: a size known only when the program runs.
        "dynamic output size: range_constraints": {
            str(k): str(v) for k, v in program.range_constraints.items()
        },
        "exported program equals eager": torch.allclose(program.module()(x), CountsPositives()(x)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(in_export_and_compile())
