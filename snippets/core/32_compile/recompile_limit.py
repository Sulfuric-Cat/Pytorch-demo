"""The recompile limit

From torch-tour core/32, torch.compile. Runs on its own; needs torch.

Generated from src/torch_tour/core/t32_compile.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import re
from typing import Any

import torch
import torch._dynamo
import torch._inductor

# Every torch log line starts with a level letter, a timestamp, the process id and
# the emitting file. Stripping that prefix leaves the part worth reading.
_LOG_PREFIX = re.compile(r"^[VIWE]\d{4} [\d:.]+ \d+ \S+\] (\[\d+/\d+(_\d+)?\] )?(\[\w+\] ?)?")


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


def _clean_log(text: str, limit: int = 60) -> str:
    lines = [_LOG_PREFIX.sub("", line) for line in text.splitlines()]
    if len(lines) > limit:
        lines = [*lines[:limit], f"... ({len(lines) - limit} more lines)"]
    return "\n".join(lines)


def recompile_limit(limit: int = 3, calls: int = 7) -> dict[str, Any]:
    """With dynamic=False every new size compiles again, until the limit is hit."""
    graphs, backend = _recorder()

    def f(x: torch.Tensor) -> torch.Tensor:
        return x * x.shape[0]

    # The per-call argument overrides the global torch.compiler.config.recompile_limit.
    compiled = torch.compile(f, backend=backend, dynamic=False, recompile_limit=limit)
    log = io.StringIO()
    rows = []
    try:
        # Hitting the limit is reported through the torch logger on stderr.
        with contextlib.redirect_stderr(log):
            for size in range(2, 2 + calls):
                out = compiled(torch.ones(size))
                rows.append(
                    {
                        "input size": size,
                        "compilations so far": len(graphs),
                        "result correct": bool(out[0] == size),
                    }
                )
    finally:
        torch.compiler.reset()
    return {
        "calls": rows,
        "global default limit": torch.compiler.config.recompile_limit,
        # After the limit the function runs as ordinary Python: correct, not compiled.
        "warning": _clean_log(log.getvalue(), limit=4),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(recompile_limit())
