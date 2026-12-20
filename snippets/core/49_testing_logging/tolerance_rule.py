"""The rule: |actual - expected| <= atol + rtol * |expected|

From torch-tour core/49, Testing, monitoring and logging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t49_testing_logging.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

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


def tolerance_rule(rtol: float = 1.3e-6, atol: float = 1e-5, seed: int = 0) -> dict[str, Any]:
    """Test many (expected, difference) pairs and record which pass.

    Near zero only atol matters, so tiny values pass even when they are off by
    100 %. For large values rtol takes over, and the allowed absolute error
    grows with the value.
    """
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for exponent in range(-7, 7):
        expected = 10.0**exponent * (1 + torch.rand(1, generator=gen).item())
        for factor in (1e-8, 1e-6, 1e-4, 1e-2):
            # Differences scaled both relative to the value and absolutely,
            # so both sides of the boundary appear at every magnitude.
            for difference in (factor * expected, factor):
                # float64 for both, so the comparison is not limited by the
                # resolution of the dtype itself.
                actual = torch.tensor(expected + difference, dtype=torch.float64)
                target = torch.tensor(expected, dtype=torch.float64)
                passed = _outcome(
                    lambda a=actual, b=target: assert_close(a, b, rtol=rtol, atol=atol)
                )
                rows.append(
                    {
                        "expected": expected,
                        "difference": abs(actual - target).item(),
                        "close": passed == "passes",
                    }
                )
    return {
        "rtol": rtol,
        "atol": atol,
        "pairs": rows,
        "passed": sum(r["close"] for r in rows),
        "failed": sum(not r["close"] for r in rows),
        # rtol and atol come as a pair: passing only one is an error.
        "rtol alone": _outcome(lambda: assert_close(1.0, 1.0, rtol=0.1)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(tolerance_rule())
