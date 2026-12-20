"""Broadcasting, one dimension at a time

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch


def broadcasting(
    shape_a: tuple[int, ...] = (3, 1), shape_b: tuple[int, ...] = (4,)
) -> dict[str, Any]:
    """Apply the broadcasting rule to two shapes and show each step.

    The rule: line the shapes up from the right; a missing dimension counts as
    1; sizes must be equal or one of them must be 1; the 1 is stretched. The
    classic bug is a `(n,)` vector meeting a `(n, 1)` column: no error, an
    `(n, n)` result.
    """
    rank = max(len(shape_a), len(shape_b))
    # Left-pad with None to show which dimensions were missing altogether.
    pad_a = (None,) * (rank - len(shape_a)) + tuple(shape_a)
    pad_b = (None,) * (rank - len(shape_b)) + tuple(shape_b)
    steps = []
    for dim, (m, n) in enumerate(zip(pad_a, pad_b, strict=True)):
        if m is None or n is None:
            rule, size = "missing on one side: treated as 1", m if n is None else n
        elif m == n:
            rule, size = "equal", m
        elif m == 1 or n == 1:
            rule, size = "one side is 1: stretched", max(m, n)
        else:
            rule, size = "different and neither is 1: error", None
        steps.append(
            {
                "dim (from the left)": dim,
                "a": "-" if m is None else m,
                "b": "-" if n is None else n,
                "result": "error" if size is None else size,
                "rule": rule,
            }
        )
    out: dict[str, Any] = {"shape_a": tuple(shape_a), "shape_b": tuple(shape_b), "steps": steps}
    try:
        # broadcast_shapes applies the rule without touching any data.
        result_shape = tuple(torch.broadcast_shapes(shape_a, shape_b))
    except RuntimeError as err:
        return out | {"result shape": None, "error": str(err)}

    a = torch.arange(math.prod(shape_a)).reshape(shape_a) * 10
    b = torch.arange(math.prod(shape_b)).reshape(shape_b)
    # broadcast_tensors returns both operands at the common shape, as views:
    # stretched dimensions get stride 0, so nothing is copied.
    wide_a, wide_b = torch.broadcast_tensors(a, b)
    return out | {
        "result shape": result_shape,
        "error": "",
        "a": a,
        "b": b,
        "a + b": a + b,
        "broadcast_tensors(a, b)[0].stride()": wide_a.stride(),
        "broadcast_tensors(a, b)[1].stride()": wide_b.stride(),
        "stretched a shares memory with a": wide_a.data_ptr() == a.data_ptr(),
        # broadcast_to stretches one tensor to a given shape (it is expand).
        "broadcast_to(b, result).shape": tuple(torch.broadcast_to(b, result_shape).shape),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(broadcasting())
