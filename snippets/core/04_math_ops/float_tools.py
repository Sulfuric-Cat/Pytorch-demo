"""Floating-point tools

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def float_tools() -> dict[str, Any]:
    """Functions that look inside a float or repair the special values."""
    one = torch.tensor(1.0)
    mantissa, exponent = torch.frexp(torch.tensor(10.0))
    broken = torch.tensor([torch.nan, torch.inf, -torch.inf, 1.5])
    return {
        # The gap between 1.0 and the next float32 is the machine epsilon.
        "nextafter(1, 2) - 1": (torch.nextafter(one, torch.tensor(2.0)) - one).item(),
        "finfo(float32).eps": torch.finfo(torch.float32).eps,
        # frexp splits x into mantissa * 2**exponent with 0.5 <= |mantissa| < 1;
        # ldexp puts it back together.
        "frexp(10.0)": (mantissa.item(), exponent.item()),
        "ldexp(mantissa, exponent)": torch.ldexp(mantissa, exponent).item(),
        # nan_to_num replaces nan with 0 and the infinities with the largest
        # finite values of the dtype, unless told otherwise.
        "nan_to_num([nan, inf, -inf, 1.5])": torch.nan_to_num(broken).tolist(),
        "nan_to_num(..., nan=0, posinf=1, neginf=-1)": torch.nan_to_num(
            broken, nan=0.0, posinf=1.0, neginf=-1.0
        ).tolist(),
        # IEEE floats have a negative zero; sign() cannot see it, signbit() can.
        "sign(-0.0)": torch.sign(torch.tensor(-0.0)).item(),
        "signbit(-0.0)": torch.signbit(torch.tensor(-0.0)).item(),
        "copysign(3.0, -0.0)": torch.copysign(torch.tensor(3.0), -0.0).item(),
        # round() rounds halves to the even neighbour, so errors do not pile up one way.
        "round([0.5, 1.5, 2.5])": torch.round(torch.tensor([0.5, 1.5, 2.5])).tolist(),
        # hypot avoids the overflow of squaring: sqrt(x*x + y*y) would give inf here.
        "hypot(3e30, 4e30)": torch.hypot(torch.tensor(3e30), torch.tensor(4e30)).item(),
        "sqrt(x*x + y*y) for the same": torch.sqrt(
            torch.tensor(3e30) ** 2 + torch.tensor(4e30) ** 2
        ).item(),
        # log(exp(-1000) + exp(-1000)) underflows to log(0) when done naively.
        "logaddexp(-1000, -1000)": torch.logaddexp(
            torch.tensor(-1000.0), torch.tensor(-1000.0)
        ).item(),
        "log(exp(-1000) + exp(-1000))": torch.log(2 * torch.exp(torch.tensor(-1000.0))).item(),
        # xlogy defines 0 * log(0) as 0, which is what entropy formulas need.
        "xlogy(0, 0)": torch.xlogy(torch.tensor(0.0), torch.tensor(0.0)).item(),
        "0 * log(0)": (torch.tensor(0.0) * torch.log(torch.tensor(0.0))).item(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(float_tools())
