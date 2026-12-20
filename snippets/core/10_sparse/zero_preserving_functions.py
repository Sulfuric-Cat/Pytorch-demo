"""Zero-preserving functions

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


def zero_preserving_functions() -> list[dict[str, Any]]:
    """Which elementwise functions accept sparse input.

    A function with f(0) = 0 can be applied to the stored values alone and the
    result has the same sparsity pattern. A function with f(0) != 0 (cos, exp)
    would have to fill in every zero, so PyTorch refuses instead of silently
    producing a dense-sized result.
    """
    # fmt: off
    names = [
        # f(0) = 0
        "abs", "asin", "asinh", "atan", "atanh", "ceil", "conj_physical", "deg2rad",
        "erf", "erfinv", "expm1", "floor", "frac", "isinf", "isnan", "isneginf",
        "isposinf", "log1p", "neg", "rad2deg", "relu", "round", "sgn", "sign",
        "signbit", "sin", "sinh", "sqrt", "tan", "tanh", "trunc",
        # f(0) != 0
        "cos", "cosh", "exp", "sigmoid", "log", "reciprocal",
    ]
    # fmt: on
    dense = torch.tensor([[0.0, 0.5, 0.0], [-0.25, 0.0, 0.75]])
    rows = []
    with _quiet(), warnings.catch_warnings():
        # sqrt and friends legitimately produce NaN for the negative entry.
        warnings.simplefilter("ignore", RuntimeWarning)
        for name in names:
            fn = getattr(torch, name)
            row: dict[str, Any] = {"function": name, "f(0)": fn(torch.tensor(0.0)).item()}
            for label, sparse in (("COO", dense.to_sparse()), ("CSR", dense.to_sparse_csr())):
                try:
                    result = fn(sparse)
                    same = torch.allclose(
                        result.to_dense().float(), fn(dense).float(), equal_nan=True
                    )
                    row[label] = "ok" if same and result.layout == sparse.layout else "differs"
                except (NotImplementedError, RuntimeError):
                    row[label] = "not supported"
            rows.append(row)
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(zero_preserving_functions())
