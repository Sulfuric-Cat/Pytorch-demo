"""ShapeEnv: symbols, guards and what is statically known

From torch-tour core/35, torch.fx. Runs on its own; needs torch.

Generated from src/torch_tour/core/t35_fx.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch._dynamo.source import ConstantSource
from torch.fx.experimental import symbolic_shapes


def shape_env(a: int = 5, b: int = 7) -> dict[str, Any]:
    """Create two symbolic ints by hand and watch Python operations turn into guards.

    Experimental. A ShapeEnv is the bookkeeper behind every symbolic size: it
    owns the symbols, their example values (hints), their ranges and the guards.
    """
    env = symbolic_shapes.ShapeEnv()

    def symbol(name: str, hint: int) -> torch.SymInt:
        # A "source" says where the value comes from, so guards can name it.
        source = ConstantSource(name)
        return env.create_symintnode(
            env.create_symbol(hint, source=source), hint=hint, source=source
        )

    sa, sb = symbol("a", a), symbol("b", b)
    steps = []

    def note(what: str, value: Any) -> None:
        steps.append(
            {
                "operation": what,
                "result": str(value),
                "guards so far": [str(g.expr) for g in env.guards],
            }
        )

    expr = sa * 2 + sb
    note("sa * 2 + sb", expr)
    free = sorted(str(s) for s in symbolic_shapes.free_symbols(expr))
    # Asking a question that needs no assumption adds no guard...
    note("statically_known_true(sa + sb > sa)", symbolic_shapes.statically_known_true(sa + sb > sa))
    # ...and one whose answer depends on the values is reported as "not known".
    note("statically_known_true(sa > 3)", symbolic_shapes.statically_known_true(sa > 3))
    # bool() on a SymBool must return something: it uses the hints and records
    # the answer as a guard, the condition under which this trace stays valid.
    note("bool(sa + sb > 10)", bool(sa + sb > 10))
    # Converting to int specializes the symbol to its hint for good.
    note("guard_int(sa)", symbolic_shapes.guard_int(sa))
    return {
        "type": type(sa).__name__,
        "is_symbolic(sa), is_symbolic(5)": (
            symbolic_shapes.is_symbolic(sa),
            symbolic_shapes.is_symbolic(5),
        ),
        "free_symbols(sa * 2 + sb)": free,
        "steps": steps,
        "ranges at the end": {str(k): str(v) for k, v in env.var_to_range.items()},
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(shape_env())
