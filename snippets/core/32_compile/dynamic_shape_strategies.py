"""Avoiding recompiles on changing sizes

From torch-tour core/32, torch.compile. Runs on its own; needs torch.

Generated from src/torch_tour/core/t32_compile.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
from typing import Any

import torch
import torch._dynamo
import torch._inductor


def _recorder() -> tuple[list[torch.fx.GraphModule], Any]:
    """A backend that keeps every graph it is given and runs it unchanged.

    A backend is any callable `(GraphModule, example_inputs) -> callable`.
    Returning `gm.forward` means "run the captured graph as ordinary Python",
    which is exactly what backend="eager" does, so the number of graphs
    collected is the number of compilations.
    """
    graphs: list[torch.fx.GraphModule] = []

    def backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
        graphs.append(gm)
        return gm.forward

    return graphs, backend


def _first_lines(err: BaseException, lines: int = 6, width: int = 200, sep: str = "\n") -> str:
    """The start of a real error message, short enough to read in a table."""
    kept = [line[:width] for line in str(err).strip().splitlines() if line.strip()][:lines]
    return f"{type(err).__name__}: " + sep.join(kept)


def dynamic_shape_strategies(first: int = 10, calls: int = 4) -> dict[str, Any]:
    """Count compilations for a run of growing input sizes under each strategy."""
    sizes = [first * (i + 1) for i in range(calls)]

    def f(x: torch.Tensor) -> torch.Tensor:
        return x * x.shape[0]

    def run(dynamic: bool | None = None, mark: Any = None, stance: str = "default") -> int:
        graphs, backend = _recorder()
        compiled = torch.compile(f, backend=backend, dynamic=dynamic)
        try:
            with torch.compiler.set_stance(stance):
                for i, size in enumerate(sizes):
                    x = torch.ones(size)
                    if mark is not None and i == 0:
                        # Marking is read at trace time, so it must be on the
                        # tensor before the first compiled call, never inside f.
                        mark(x, 0)
                    compiled(x)
        finally:
            torch.compiler.reset()
        return len(graphs)

    def run_with_sources() -> int:
        graphs, backend = _recorder()
        compiled = torch.compile(f, backend=backend)
        try:
            # Names an input by its "source": L['x'] is the local variable x.
            with torch.compiler.config.patch(dynamic_sources="L['x']"):
                compiled(torch.ones(sizes[0]))
            for size in sizes[1:]:
                compiled(torch.ones(size))
        finally:
            torch.compiler.reset()
        return len(graphs)

    counts = {
        "dynamic=False": run(dynamic=False),
        "dynamic=None (default)": run(),
        "dynamic=True": run(dynamic=True),
        "mark_dynamic(x, 0)": run(mark=torch._dynamo.mark_dynamic),
        "maybe_mark_dynamic(x, 0)": run(mark=torch._dynamo.maybe_mark_dynamic),
        "config dynamic_sources": run_with_sources(),
        'stance "eager_then_compile"': run(stance="eager_then_compile"),
    }

    # mark_dynamic is a promise. Code that branches on the exact size breaks it,
    # and the compiler reports that instead of silently specializing.
    def specializes(x: torch.Tensor) -> torch.Tensor:
        return x + 1 if x.shape[0] == first else x - 1

    x = torch.ones(first)
    torch._dynamo.mark_dynamic(x, 0)
    try:
        # The failure is also logged at error level; keep stderr quiet.
        with contextlib.redirect_stderr(io.StringIO()):
            torch.compile(specializes, backend="eager")(x)
        violated = "no error"
    except Exception as err:
        violated = _first_lines(err, lines=2, width=260)
    finally:
        torch.compiler.reset()
    return {"sizes": sizes, "compilations": counts, "mark_dynamic on specializing code": violated}


if __name__ == "__main__":
    from pprint import pprint

    pprint(dynamic_shape_strategies())
