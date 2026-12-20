"""Aliases: several names, one function

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def aliases() -> list[dict[str, Any]]:
    """NumPy-style names torch accepts next to its own. Both spellings do the same thing."""
    x = torch.linspace(-0.9, 0.9, 7)
    y = torch.linspace(1.0, 2.0, 7)
    pairs = {
        ("absolute", "abs"): (torch.absolute(x), torch.abs(x)),
        ("arccos", "acos"): (torch.arccos(x), torch.acos(x)),
        ("arcsin", "asin"): (torch.arcsin(x), torch.asin(x)),
        ("arctan", "atan"): (torch.arctan(x), torch.atan(x)),
        ("arccosh", "acosh"): (torch.arccosh(y), torch.acosh(y)),
        ("arcsinh", "asinh"): (torch.arcsinh(x), torch.asinh(x)),
        ("arctanh", "atanh"): (torch.arctanh(x), torch.atanh(x)),
        ("arctan2", "atan2"): (torch.arctan2(x, y), torch.atan2(x, y)),
        ("clip", "clamp"): (torch.clip(x, -0.5, 0.5), torch.clamp(x, -0.5, 0.5)),
        ("divide", "div"): (torch.divide(x, y), torch.div(x, y)),
        ("true_divide", "div"): (torch.true_divide(x, y), torch.div(x, y)),
        ("multiply", "mul"): (torch.multiply(x, y), torch.mul(x, y)),
        ("subtract", "sub"): (torch.subtract(x, y), torch.sub(x, y)),
        ("negative", "neg"): (torch.negative(x), torch.neg(x)),
        ("fix", "trunc"): (torch.fix(x * 3), torch.trunc(x * 3)),
        ("greater", "gt"): (torch.greater(x, 0), torch.gt(x, 0)),
        ("greater_equal", "ge"): (torch.greater_equal(x, 0), torch.ge(x, 0)),
        ("less", "lt"): (torch.less(x, 0), torch.lt(x, 0)),
        ("less_equal", "le"): (torch.less_equal(x, 0), torch.le(x, 0)),
        ("not_equal", "ne"): (torch.not_equal(x, 0), torch.ne(x, 0)),
    }
    # equal_nan matters for acosh and friends: nan == nan is False, yet two
    # nans in the same place are "the same result" for this comparison.
    return [
        {
            "alias": f"torch.{alias}",
            "same as": f"torch.{name}",
            "identical results": bool(torch.allclose(a.double(), b.double(), equal_nan=True)),
        }
        for (alias, name), (a, b) in pairs.items()
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(aliases())
