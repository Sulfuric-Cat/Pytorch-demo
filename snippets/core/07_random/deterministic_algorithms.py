"""Deterministic algorithms: error, warn or allow

From torch-tour core/07, Random numbers and reproducibility. Runs on its own; needs torch.

Generated from src/torch_tour/core/t07_random.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch


def _nondeterministic_op() -> torch.Tensor:
    # put_ with repeated indices and accumulate=False: which of the two writes
    # wins is unspecified, so PyTorch has no deterministic implementation.
    return torch.zeros(3).put_(torch.tensor([0, 0]), torch.tensor([1.0, 2.0]), accumulate=False)


def deterministic_algorithms() -> dict[str, Any]:
    """Ask PyTorch to refuse operations whose result can differ between runs.

    Seeds fix the random numbers, but some kernels are nondeterministic for
    other reasons (parallel scatter order, cuDNN algorithm choice).
    `torch.use_deterministic_algorithms(True)` selects deterministic variants
    where they exist and raises where they do not.
    """
    saved_mode = torch.get_deterministic_debug_mode()
    out: dict[str, Any] = {
        "enabled by default": torch.are_deterministic_algorithms_enabled(),
        "debug mode by default (0=default, 1=warn, 2=error)": saved_mode,
    }
    try:
        torch.use_deterministic_algorithms(True)
        out["after use_deterministic_algorithms(True): enabled"] = (
            torch.are_deterministic_algorithms_enabled()
        )
        try:
            _nondeterministic_op()
            out["put_ with accumulate=False"] = "ran"
        except RuntimeError as err:
            out["put_ with accumulate=False"] = "RuntimeError: " + str(err).split(". ")[0]

        # warn_only=True is for finding every offending op in one run instead
        # of fixing them one crash at a time.
        torch.use_deterministic_algorithms(True, warn_only=True)
        out["warn_only: is_deterministic_algorithms_warn_only_enabled()"] = (
            torch.is_deterministic_algorithms_warn_only_enabled()
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _nondeterministic_op()
        out["warn_only: put_ gave"] = f"{caught[0].category.__name__} and ran"

        # The debug mode is the same switch under another name: it accepts
        # "default", "warn", "error" or 0, 1, 2.
        modes = {}
        for mode in ("default", "warn", "error"):
            torch.set_deterministic_debug_mode(mode)
            modes[mode] = {
                "get_deterministic_debug_mode()": torch.get_deterministic_debug_mode(),
                "enabled": torch.are_deterministic_algorithms_enabled(),
                "warn only": torch.is_deterministic_algorithms_warn_only_enabled(),
            }
        out["set_deterministic_debug_mode"] = modes
    finally:
        # Process-wide flag: leaving it on would make unrelated demos raise.
        torch.set_deterministic_debug_mode(saved_mode)
    out["restored: enabled"] = torch.are_deterministic_algorithms_enabled()
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(deterministic_algorithms())
