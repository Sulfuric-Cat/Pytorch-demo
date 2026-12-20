"""torch.set_warn_always

From torch-tour core/49, Testing, monitoring and logging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t49_testing_logging.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
import torch._logging
import torch.monitor


def warn_always(calls: int = 3) -> dict[str, Any]:
    """Many warnings from torch's C++ core fire once per process. set_warn_always
    makes them fire on every call, which is what you want in tests that check
    for a warning."""
    x = torch.ones(2, 3, 4)

    def count_warnings() -> int:
        # Python's own filter would also hide repeats; "always" takes it out
        # of the picture so only torch's once-per-process rule is measured.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(calls):
                # .T on a 3-D tensor is deprecated: a C++ warning that fires once.
                _ = x.T
        return len(caught)

    previous = torch.is_warn_always_enabled()
    try:
        torch.set_warn_always(False)
        once = count_warnings()
        torch.set_warn_always(True)
        enabled = torch.is_warn_always_enabled()
        always = count_warnings()
    finally:
        torch.set_warn_always(previous)
    return {
        "calls": calls,
        # 1 the first time in a process, 0 afterwards: the flag is global.
        "warnings with warn_always off": once,
        "is_warn_always_enabled() while on": enabled,
        "warnings with warn_always on": always,
        "restored to": torch.is_warn_always_enabled(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(warn_always())
