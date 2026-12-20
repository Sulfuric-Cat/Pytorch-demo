"""Symbolic numbers: SymInt, SymFloat, SymBool

From torch-tour core/34, Control flow operators and symbolic numbers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t34_control_flow.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.fx.experimental.proxy_tensor import make_fx


def symbolic_numbers(rows: int = 3, cols: int = 4) -> list[dict[str, str]]:
    """Trace a function symbolically and record what arithmetic on its sizes produces.

    On plain Python numbers the sym_* helpers behave like their builtins; on
    symbolic numbers they build expressions instead of forcing a value.
    """
    seen: dict[str, Any] = {}

    def f(x: torch.Tensor) -> torch.Tensor:
        n, m = x.shape
        seen["x.shape[0]"] = (n, rows)
        seen["n * 2 + m"] = (n * 2 + m, rows * 2 + cols)
        seen["n > m"] = (n > m, rows > cols)
        seen["torch.sym_not(n > m)"] = (torch.sym_not(n > m), not rows > cols)
        seen["torch.sym_float(n) / 2"] = (torch.sym_float(n) / 2, rows / 2)
        seen["torch.sym_int(torch.sym_float(n) / 2)"] = (
            torch.sym_int(torch.sym_float(n) / 2),
            int(rows / 2),
        )
        # max(n, m) would have to decide n < m now, which specializes the trace.
        seen["torch.sym_max(n, m)"] = (torch.sym_max(n, m), max(rows, cols))
        seen["torch.sym_min(n, m)"] = (torch.sym_min(n, m), min(rows, cols))
        seen["torch.sym_ite(n > 1, n, m)"] = (
            torch.sym_ite(n > 1, n, m),
            rows if rows > 1 else cols,
        )
        seen["torch.sym_sum([n, m, 1])"] = (torch.sym_sum([n, m, 1]), rows + cols + 1)
        seen["torch.sym_sqrt(n)"] = (torch.sym_sqrt(n), rows**0.5)
        return x.reshape(n * m)

    # tracing_mode="symbolic" gives every input size a symbol instead of a number.
    make_fx(f, tracing_mode="symbolic")(torch.zeros(rows, cols))
    table = []
    for label, (symbolic, plain) in seen.items():
        is_symbolic = isinstance(symbolic, torch.SymInt | torch.SymFloat | torch.SymBool)
        table.append(
            {
                "expression": label,
                "type while tracing": type(symbolic).__name__,
                "symbolic value": str(symbolic),
                # Every symbolic number remembers the value it had in the
                # example ("hint"), which is how tracing can still take branches.
                "hint": str(symbolic.node.hint) if is_symbolic else "",
                "same with Python numbers": str(plain),
            }
        )
    return table


if __name__ == "__main__":
    from pprint import pprint

    pprint(symbolic_numbers())
