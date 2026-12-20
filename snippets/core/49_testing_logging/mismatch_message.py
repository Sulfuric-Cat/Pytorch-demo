"""A readable mismatch message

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


def mismatch_message(wrong: int = 3, size: int = 100, error: float = 1e-3) -> dict[str, Any]:
    """What assert_close prints when a few elements are off.

    It counts the mismatches and points to the worst absolute and relative
    error, which says more than "False" from torch.allclose.
    """
    gen = torch.Generator().manual_seed(0)
    expected = torch.randn(size, generator=gen)
    actual = expected.clone()
    positions = torch.randperm(size, generator=gen)[:wrong]
    actual[positions] += error
    default = _outcome(lambda: assert_close(actual, expected))
    # msg can be a string (replaces the message) or a callable (wraps it), the
    # place to add context such as which input or seed failed.
    wrapped = _outcome(
        lambda: assert_close(actual, expected, msg=lambda text: f"seed 0, size {size}\n\n{text}")
    )
    return {
        "perturbed positions": sorted(positions.tolist()),
        "torch.allclose(actual, expected)": torch.allclose(actual, expected),
        "assert_close message": default,
        "with msg=callable": wrapped,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(mismatch_message())
