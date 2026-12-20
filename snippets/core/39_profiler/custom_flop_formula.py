"""register_flop_formula: teach the counter a custom operator

From torch-tour core/39, Profiler. Runs on its own; needs torch.

Generated from src/torch_tour/core/t39_profiler.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.flop_counter import FlopCounterMode, flop_registry, register_flop_formula


def _custom_ops() -> tuple[Any, Any]:
    """Two identical custom operators, defined once per process: one will get a
    FLOP formula, the other never does."""
    try:
        return torch.ops.tour39.scores, torch.ops.tour39.scores_no_formula
    except AttributeError:
        pass

    def scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return q @ k.transpose(-1, -2)

    for name in ("scores", "scores_no_formula"):
        op = torch.library.custom_op(f"tour39::{name}", scores, mutates_args=())
        # The fake implementation tells shape-only tracing what comes out.
        op.register_fake(lambda q, k: q.new_empty(*q.shape[:-1], k.shape[-2]))
    return torch.ops.tour39.scores, torch.ops.tour39.scores_no_formula


def _scores_flop(q_shape, k_shape, *args, out_shape=None, **kwargs) -> int:
    """FLOPs of q @ k.T from the shapes alone, in the convention of the built-in
    formulas: every multiply-add counts as two operations."""
    return q_shape[-2] * k_shape[-2] * 2 * q_shape[-1]


def custom_flop_formula(rows: int = 16, cols: int = 24, dim: int = 8) -> dict[str, Any]:
    """Give a custom operator a FLOP formula so that it shows up in the count.

    An operator without a formula still runs and silently counts as 0 FLOPs, so
    a model built on custom operators looks cheaper than it is.
    """
    op, plain = _custom_ops()
    q, k = torch.randn(rows, dim), torch.randn(cols, dim)

    with FlopCounterMode(display=False) as silent:
        plain(q, k)

    # custom_mapping gives one counter its own formulas. Nothing global changes,
    # which makes it the right tool for a one-off measurement.
    with FlopCounterMode(display=False, custom_mapping={plain: _scores_flop}) as mapped:
        plain(q, k)

    # register_flop_formula adds the formula for every counter in the process.
    # The registry rejects a second registration of the same operator, so code
    # that may run twice has to check first.
    if op not in flop_registry:
        register_flop_formula(op)(_scores_flop)
    with FlopCounterMode(display=False) as registered:
        op(q, k)
    return {
        "flops without a formula": silent.get_total_flops(),
        "flops with custom_mapping": mapped.get_total_flops(),
        "flops after register_flop_formula": registered.get_total_flops(),
        "expected rows * cols * 2 * dim": rows * cols * 2 * dim,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(custom_flop_formula())
