"""assert_close: what else is compared

From torch-tour core/49, Testing, monitoring and logging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t49_testing_logging.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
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


def assert_close_checks() -> list[dict[str, str]]:
    """Every check besides the values, each shown failing and then relaxed.

    Defaults are strict on purpose: a float64 result where float32 was
    expected, or a tensor on the wrong device, is usually a bug even when the
    numbers agree.
    """
    x = torch.arange(6.0).reshape(2, 3)
    # Same values, transposed memory: strides (1, 2) instead of (3, 1).
    x_t_layout = x.t().contiguous().t()
    nan = torch.tensor([1.0, math.nan])
    # The meta device has shapes and dtypes but no data, so assert_close
    # compares only attributes. It stands in for a second device on CPU-only
    # machines; on a GPU machine the same rule applies to cuda vs cpu.
    meta = x.to("meta")
    cases = [
        ("dtype: float64 vs float32", lambda **kw: assert_close(x.double(), x, **kw)),
        ("device: meta vs cpu", lambda **kw: assert_close(meta, x, **kw)),
        ("layout: sparse COO vs strided", lambda **kw: assert_close(x.to_sparse(), x, **kw)),
        ("stride: (1, 2) vs (3, 1)", lambda **kw: assert_close(x_t_layout, x, **kw)),
        ("NaN in both", lambda **kw: assert_close(nan, nan.clone(), **kw)),
        ("Python int vs float", lambda **kw: assert_close(1, 1.0, **kw)),
        (
            "Parameter vs Tensor",
            lambda **kw: assert_close(torch.nn.Parameter(x), x, **kw),
        ),
    ]
    relax = [
        {"check_dtype": False},
        {"check_device": False},
        {"check_layout": False},
        # check_stride is the one check that is off by default.
        {"check_stride": True},
        {"equal_nan": True},
        {"check_dtype": False},
        {"allow_subclasses": False},
    ]
    rows = []
    for (name, check), options in zip(cases, relax, strict=True):
        option = ", ".join(f"{k}={v}" for k, v in options.items())
        rows.append(
            {
                "case": name,
                "default": _outcome(check),
                "with": option,
                "result": _outcome(lambda check=check, options=options: check(**options)),
            }
        )
    # Containers are compared element by element: the container types may
    # differ, but lengths and keys must match.
    rows.append(
        {
            "case": "dict of list vs dict of tuple",
            "default": _outcome(lambda: assert_close({"a": x, "b": [1.0]}, {"b": (1.0,), "a": x})),
            "with": "",
            "result": "",
        }
    )
    rows.append(
        {
            "case": "shapes (2, 2) vs (2, 3)",
            "default": _outcome(lambda: assert_close(x[:, :2], x)),
            "with": "",
            "result": "never relaxed: shapes must always match",
        }
    )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(assert_close_checks())
