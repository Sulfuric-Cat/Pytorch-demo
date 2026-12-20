"""Checking sparse tensor invariants

From torch-tour core/10, Sparse tensors. Runs on its own; needs torch.

Generated from src/torch_tour/core/t10_sparse.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator
from typing import Any

import torch


@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    """Mute the one-time "Sparse CSR tensor support is in beta state" notice.

    PyTorch emits it once per process when the first compressed tensor is
    created; whichever demo ran first would otherwise print it.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
        yield


def invariants() -> dict[str, Any]:
    """Four ways to turn on validation of index arrays, and why to bother.

    Kernels trust the indices. An out-of-range index is therefore not an
    exception but an out-of-bounds memory access, so untrusted or hand-built
    index arrays should always be checked. The checks are off by default
    because they cost a pass over the indices.
    """
    checker = torch.sparse.check_sparse_tensor_invariants
    was_enabled = checker.is_enabled()
    # Index 5 does not fit into a size of 3. (The demo never reads this tensor.)
    bad_indices, bad_values = [[0, 5]], [1.0, 2.0]
    out: dict[str, Any] = {"checks enabled by default": was_enabled}

    def attempt(**kw: Any) -> str:
        try:
            torch.sparse_coo_tensor(bad_indices, bad_values, (3,), **kw)
            return "built without complaint"
        except RuntimeError as err:
            return "RuntimeError: " + str(err)

    try:
        out["check_invariants=False"] = attempt(check_invariants=False)
        # 1. Per call.
        out["check_invariants=True"] = attempt(check_invariants=True)
        # 2. For a block of code (also usable as a function decorator).
        with checker():
            out["inside `with check_sparse_tensor_invariants():`"] = attempt()
            out["is_enabled() inside the block"] = checker.is_enabled()
        out["is_enabled() after the block"] = checker.is_enabled()
        # 3. Process-wide, e.g. while debugging.
        checker.enable()
        out["after enable()"] = attempt()
        with _quiet():
            try:
                # The compressed layouts have their own rules, e.g. the last
                # row pointer must equal the number of stored elements.
                torch.sparse_csr_tensor([0, 1, 3], [0, 1], [1.0, 2.0])
            except RuntimeError as err:
                out["sparse_csr_tensor([0, 1, 3], [0, 1], [1, 2])"] = "RuntimeError: " + str(err)
    finally:
        # Global switch: put it back the way it was found.
        if was_enabled:
            checker.enable()
        else:
            checker.disable()
    out["restored to"] = checker.is_enabled()
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(invariants())
