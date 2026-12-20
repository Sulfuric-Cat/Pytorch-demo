"""assert_close: default tolerances per dtype

From torch-tour core/49, Testing, monitoring and logging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t49_testing_logging.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import re
import warnings
from typing import Any

import torch
import torch._logging
import torch.monitor
from torch.testing import assert_close


def _outcome(check: Any) -> str:
    """Run one assert_close call and describe what happened in one string."""
    try:
        check()
        return "passes"
    except (AssertionError, TypeError, ValueError) as err:
        return f"{type(err).__name__}: {str(err).strip()}"


_ALLOWED = re.compile(r"\(up to ([0-9.e+-]+) allowed\)")


def default_tolerances() -> list[dict[str, Any]]:
    """Read the default rtol and atol of each dtype from assert_close itself.

    The failure message states the allowance it used, so comparing 0 with 1
    reveals the defaults without relying on a private table.
    """
    dtypes = [
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.complex32,
        torch.complex64,
        torch.complex128,
        torch.int64,
        torch.bool,
    ]
    rows = []
    for dtype in dtypes:
        with warnings.catch_warnings():
            # complex32 is experimental and warns on creation; not our point here.
            warnings.filterwarnings("ignore", message="ComplexHalf support is experimental")
            zero, one = torch.zeros(1, dtype=dtype), torch.ones(1, dtype=dtype)
            message = _outcome(lambda one=one, zero=zero: assert_close(one, zero))
        allowed = _ALLOWED.findall(message)
        rows.append(
            {
                "dtype": str(dtype).removeprefix("torch."),
                # Integer and bool tensors have no tolerance at all: the message
                # says "not equal" instead of "not close" and states no limit.
                "atol": float(allowed[0]) if allowed else 0.0,
                "rtol": float(allowed[1]) if allowed else 0.0,
                "message says": message.splitlines()[0].removeprefix("AssertionError: "),
                # The spacing of floats near 1, for comparison: every default
                # rtol is at least this large, so results that differ only by
                # rounding in the last bit pass.
                "eps": torch.finfo(dtype).eps if dtype.is_floating_point else "",
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(default_tolerances())
