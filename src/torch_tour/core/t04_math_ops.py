"""core/04 · Elementwise math, broadcasting and reductions.

Nearly every model is built from three moves: apply a function to each element,
combine tensors of different shapes by broadcasting, and collapse a dimension
with a reduction. This topic walks through all of torch's functions of those
kinds, and through the corners where they surprise: integer division, NaN,
ties, and shapes that broadcast when you did not mean them to.

Docs: https://docs.pytorch.org/docs/stable/torch.html#math-operations
      https://docs.pytorch.org/docs/stable/notes/broadcasting.html
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch

from torch_tour.registry import Api, Topic, demo

_POINTWISE = (
    "abs absolute acos arccos acosh arccosh add addcdiv addcmul asin arcsin asinh arcsinh "
    "atan arctan atanh arctanh atan2 arctan2 bitwise_not bitwise_and bitwise_or bitwise_xor "
    "bitwise_left_shift bitwise_right_shift ceil clamp clip copysign cos cosh deg2rad div divide "
    "digamma erf erfc erfinv exp exp2 expm1 fix float_power floor floor_divide fmod frac frexp "
    "gradient ldexp lerp lgamma log log10 log1p log2 logaddexp logaddexp2 logical_and "
    "logical_not logical_or logical_xor logit hypot i0 igamma igammac mul multiply mvlgamma "
    "nan_to_num neg negative nextafter polygamma positive pow rad2deg reciprocal remainder "
    "round rsqrt sigmoid sign sgn signbit sin sinc sinh softmax sqrt square sub subtract tan "
    "tanh true_divide trunc xlogy heaviside"
)
_REDUCTIONS = (
    "argmax argmin amax amin aminmax all any max min dist logsumexp mean nanmean median "
    "nanmedian mode nansum prod quantile nanquantile std std_mean sum unique "
    "unique_consecutive var var_mean count_nonzero"
)
_COMPARISONS = (
    "allclose argsort eq equal ge greater_equal gt greater isclose isfinite isin isinf "
    "isposinf isneginf isnan isreal kthvalue le less_equal lt less maximum minimum fmax fmin "
    "ne not_equal sort topk msort"
)
_OTHER = (
    "atleast_1d atleast_2d atleast_3d bincount block_diag broadcast_tensors broadcast_to "
    "broadcast_shapes bucketize cartesian_prod cdist combinations corrcoef cov cross cummax "
    "cummin cumprod cumsum diag diag_embed diagflat diagonal diff einsum kron gcd histc "
    "histogram histogramdd meshgrid lcm logcumsumexp renorm searchsorted tensordot trace tril "
    "tril_indices triu triu_indices vander"
)
_CONSTANTS = "pi e inf nan newaxis"

TOPIC = Topic(
    id="core/04",
    title="Elementwise math, broadcasting and reductions",
    summary=(
        "Broadcasting shape by shape, every pointwise function plotted in families, "
        "reductions with dim and keepdim, comparisons and sorting, cumulative ops, einsum "
        "and the rest of torch's math toolbox."
    ),
    apis=tuple(
        Api(f"torch.{name}")
        for group in (_CONSTANTS, _POINTWISE, _REDUCTIONS, _COMPARISONS, _OTHER)
        for name in group.split()
    ),
    docs=(
        "https://docs.pytorch.org/docs/stable/torch.html#math-operations",
        "https://docs.pytorch.org/docs/stable/notes/broadcasting.html",
        "https://docs.pytorch.org/docs/stable/generated/torch.einsum.html",
    ),
)

Fn = Callable[[torch.Tensor], torch.Tensor]
Fn2 = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@demo("Constants")
def constants() -> dict[str, Any]:
    """The five module-level constants, and the two that do not behave like numbers."""
    x = torch.arange(3)
    return {
        # pi, e, inf and nan are plain Python floats, the same objects math has.
        "torch.pi": torch.pi,
        "torch.e": torch.e,
        "type(torch.pi)": type(torch.pi).__name__,
        "torch.pi == math.pi": torch.pi == math.pi,
        "torch.inf": torch.inf,
        "torch.inf - torch.inf": torch.inf - torch.inf,
        # nan is the only value that is not equal to itself, which is why
        # `x == torch.nan` can never find it; use torch.isnan.
        "torch.nan == torch.nan": torch.nan == torch.nan,
        "isnan(tensor(nan))": torch.isnan(torch.tensor(torch.nan)).item(),
        # newaxis is None under a readable name: indexing with it adds a dimension.
        "torch.newaxis is None": torch.newaxis is None,
        "arange(3)[:, torch.newaxis].shape": tuple(x[:, torch.newaxis].shape),
        "arange(3)[torch.newaxis, :].shape": tuple(x[torch.newaxis, :].shape),
    }


@demo("Broadcasting, one dimension at a time")
def broadcasting(
    shape_a: tuple[int, ...] = (3, 1), shape_b: tuple[int, ...] = (4,)
) -> dict[str, Any]:
    """Apply the broadcasting rule to two shapes and show each step.

    The rule: line the shapes up from the right; a missing dimension counts as
    1; sizes must be equal or one of them must be 1; the 1 is stretched. The
    classic bug is a `(n,)` vector meeting a `(n, 1)` column: no error, an
    `(n, n)` result.
    """
    rank = max(len(shape_a), len(shape_b))
    # Left-pad with None to show which dimensions were missing altogether.
    pad_a = (None,) * (rank - len(shape_a)) + tuple(shape_a)
    pad_b = (None,) * (rank - len(shape_b)) + tuple(shape_b)
    steps = []
    for dim, (m, n) in enumerate(zip(pad_a, pad_b, strict=True)):
        if m is None or n is None:
            rule, size = "missing on one side: treated as 1", m if n is None else n
        elif m == n:
            rule, size = "equal", m
        elif m == 1 or n == 1:
            rule, size = "one side is 1: stretched", max(m, n)
        else:
            rule, size = "different and neither is 1: error", None
        steps.append(
            {
                "dim (from the left)": dim,
                "a": "-" if m is None else m,
                "b": "-" if n is None else n,
                "result": "error" if size is None else size,
                "rule": rule,
            }
        )
    out: dict[str, Any] = {"shape_a": tuple(shape_a), "shape_b": tuple(shape_b), "steps": steps}
    try:
        # broadcast_shapes applies the rule without touching any data.
        result_shape = tuple(torch.broadcast_shapes(shape_a, shape_b))
    except RuntimeError as err:
        return out | {"result shape": None, "error": str(err)}

    a = torch.arange(math.prod(shape_a)).reshape(shape_a) * 10
    b = torch.arange(math.prod(shape_b)).reshape(shape_b)
    # broadcast_tensors returns both operands at the common shape, as views:
    # stretched dimensions get stride 0, so nothing is copied.
    wide_a, wide_b = torch.broadcast_tensors(a, b)
    return out | {
        "result shape": result_shape,
        "error": "",
        "a": a,
        "b": b,
        "a + b": a + b,
        "broadcast_tensors(a, b)[0].stride()": wide_a.stride(),
        "broadcast_tensors(a, b)[1].stride()": wide_b.stride(),
        "stretched a shares memory with a": wide_a.data_ptr() == a.data_ptr(),
        # broadcast_to stretches one tensor to a given shape (it is expand).
        "broadcast_to(b, result).shape": tuple(torch.broadcast_to(b, result_shape).shape),
    }


def unary_families() -> dict[str, tuple[tuple[float, float], dict[str, Fn]]]:
    """family -> ((x_min, x_max), {label: function of one tensor})."""
    return {
        "trigonometric": (
            (-2 * torch.pi, 2 * torch.pi),
            {"sin": torch.sin, "cos": torch.cos, "tan": torch.tan, "sinc": torch.sinc},
        ),
        "inverse trigonometric": (
            # asin and acos are only defined on [-1, 1]; outside they return nan.
            (-2.0, 2.0),
            {"asin": torch.asin, "acos": torch.acos, "atan": torch.atan},
        ),
        "hyperbolic": (
            (-3.0, 3.0),
            {
                "sinh": torch.sinh,
                "cosh": torch.cosh,
                "tanh": torch.tanh,
                "asinh": torch.asinh,
                "acosh": torch.acosh,
                "atanh": torch.atanh,
            },
        ),
        "exponential and logarithm": (
            (-2.0, 4.0),
            {
                "exp": torch.exp,
                "exp2": torch.exp2,
                # expm1 and log1p are exp(x) - 1 and log(1 + x) computed without
                # the cancellation that ruins them for tiny x.
                "expm1": torch.expm1,
                "log": torch.log,
                "log2": torch.log2,
                "log10": torch.log10,
                "log1p": torch.log1p,
                "sigmoid": torch.sigmoid,
                "logit": torch.logit,
            },
        ),
        "powers and roots": (
            (-2.0, 4.0),
            {
                "square": torch.square,
                "pow(x, 3)": lambda x: torch.pow(x, 3),
                "pow(2, x)": lambda x: torch.pow(2, x),
                # float_power always computes in float64 (complex128), whatever comes in.
                "float_power(x, 0.5)": lambda x: torch.float_power(x, 0.5),
                "sqrt": torch.sqrt,
                "rsqrt": torch.rsqrt,
                "reciprocal": torch.reciprocal,
            },
        ),
        "rounding": (
            (-2.5, 2.5),
            {
                "floor": torch.floor,
                "ceil": torch.ceil,
                # round goes to the nearest even integer at .5 ("banker's rounding").
                "round": torch.round,
                "trunc": torch.trunc,
                "fix": torch.fix,
                "frac": torch.frac,
                "round(decimals=1)": lambda x: torch.round(x, decimals=1),
            },
        ),
        "sign and magnitude": (
            (-2.0, 2.0),
            {
                "abs": torch.abs,
                "neg": torch.neg,
                "positive": torch.positive,
                "sign": torch.sign,
                # sgn equals sign for real input and extends it to complex numbers.
                "sgn": torch.sgn,
                "signbit": lambda x: torch.signbit(x).float(),
                # The second argument is the value at exactly 0. It must have
                # the dtype of the first: heaviside does not promote.
                "heaviside(x, 0.5)": lambda x: torch.heaviside(x, x.new_tensor(0.5)),
                "copysign(1, x)": lambda x: torch.copysign(torch.ones_like(x), x),
            },
        ),
        "clamp and interpolate": (
            (-2.0, 2.0),
            {
                "clamp(x, -1, 1)": lambda x: torch.clamp(x, -1, 1),
                "clamp(x, min=0)": lambda x: torch.clamp(x, min=0),
                "clip(x, max=0.5)": lambda x: torch.clip(x, max=0.5),
                # lerp(start, end, w) = start + w * (end - start); here w runs along x.
                # (Like heaviside, lerp wants all three tensors in one dtype.)
                "lerp(-1, 3, x)": lambda x: torch.lerp(x.new_tensor(-1.0), x.new_tensor(3.0), x),
                "deg2rad": torch.deg2rad,
                "rad2deg": torch.rad2deg,
            },
        ),
        "special functions": (
            (-3.0, 3.0),
            {
                "erf": torch.erf,
                "erfc": torch.erfc,
                "erfinv": torch.erfinv,
                "lgamma": torch.lgamma,
                "digamma": torch.digamma,
                "polygamma(1, x)": lambda x: torch.polygamma(1, x),
                # mvlgamma is only meaningful for x > (p - 1) / 2. torch does not
                # check and returns numbers elsewhere, so the rest is masked here.
                "mvlgamma(x, p=2)": lambda x: torch.where(
                    x > 0.5, torch.mvlgamma(x, p=2), torch.nan
                ),
                "i0": torch.i0,
                "igamma(2, x)": lambda x: torch.igamma(torch.full_like(x, 2.0), x),
                "igammac(2, x)": lambda x: torch.igammac(torch.full_like(x, 2.0), x),
                "xlogy(x, x)": lambda x: torch.xlogy(x, x),
            },
        ),
    }


@demo("Gallery of pointwise functions")
def pointwise_gallery(family: str = "trigonometric", points: int = 401) -> dict[str, Any]:
    """Evaluate one family of elementwise functions on a grid of x values.

    Where a function is undefined (log of a negative number, asin outside
    [-1, 1]) torch returns nan instead of raising; the plots show those
    stretches as gaps.
    """
    families = unary_families()
    if family not in families:
        raise ValueError(f"family must be one of {list(families)}")
    (low, high), functions = families[family]
    # float64 so that the curves are limited by the functions, not by rounding.
    x = torch.linspace(low, high, points, dtype=torch.float64)
    return {
        "family": family,
        "x": x,
        "curves": {name: fn(x) for name, fn in functions.items()},
        "choices": list(families),
    }


def binary_families() -> dict[str, dict[str, Fn2]]:
    """family -> {label: function of two tensors}."""
    return {
        "arithmetic": {
            "add": torch.add,
            "sub": torch.sub,
            "mul": torch.mul,
            "div": torch.div,
            # A negative base with a fractional exponent has no real result: nan.
            "pow": torch.pow,
            "atan2(y, x)": lambda x, y: torch.atan2(y, x),
            "hypot": torch.hypot,
            "copysign": torch.copysign,
        },
        "division and remainder": {
            "div": torch.div,
            "div(rounding_mode='trunc')": lambda x, y: torch.div(x, y, rounding_mode="trunc"),
            "div(rounding_mode='floor')": lambda x, y: torch.div(x, y, rounding_mode="floor"),
            "floor_divide": torch.floor_divide,
            # fmod takes the sign of the dividend, remainder the sign of the divisor.
            "fmod": torch.fmod,
            "remainder": torch.remainder,
        },
        "max, min and log-space sums": {
            "maximum": torch.maximum,
            "minimum": torch.minimum,
            "fmax": torch.fmax,
            "fmin": torch.fmin,
            # log(exp(x) + exp(y)) without overflow; the base-2 twin uses 2**x.
            "logaddexp": torch.logaddexp,
            "logaddexp2": torch.logaddexp2,
            "xlogy": torch.xlogy,
            "heaviside": torch.heaviside,
        },
    }


@demo("Gallery of two-argument functions")
def binary_gallery(family: str = "arithmetic", points: int = 60) -> dict[str, Any]:
    """Evaluate a family of two-argument functions on a square grid of (x, y)."""
    families = binary_families()
    if family not in families:
        raise ValueError(f"family must be one of {list(families)}")
    # An even number of points keeps 0 itself off the grid, where div and
    # fmod would produce inf and nan.
    axis = torch.linspace(-3, 3, points, dtype=torch.float64)
    # indexing="xy": the first output varies along columns, like the x of a plot.
    x, y = torch.meshgrid(axis, axis, indexing="xy")
    return {
        "family": family,
        "axis": axis,
        "surfaces": {name: fn(x, y) for name, fn in families[family].items()},
        "choices": list(families),
    }


@demo("Aliases: several names, one function")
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


@demo("Integer division and remainders")
def division_modes() -> list[dict[str, Any]]:
    """Seven ways to divide, on operands of every sign combination.

    `/` on integer tensors gives floats (true division). The rounding variants
    differ only for negative results, which is exactly where bugs hide.
    """
    rows = []
    for a, b in ((7, 2), (-7, 2), (7, -2), (-7, -2)):
        x, y = torch.tensor(a), torch.tensor(b)
        rows.append(
            {
                "a": a,
                "b": b,
                "a / b  (div, true_divide)": torch.div(x, y).item(),
                # trunc rounds toward zero (what C does), floor toward minus infinity.
                "div(rounding_mode='trunc')": torch.div(x, y, rounding_mode="trunc").item(),
                "div(rounding_mode='floor')": torch.div(x, y, rounding_mode="floor").item(),
                # `//` is floor_divide: the same as rounding_mode="floor".
                "a // b  (floor_divide)": torch.floor_divide(x, y).item(),
                # fmod pairs with trunc: a == trunc(a / b) * b + fmod(a, b).
                "fmod(a, b)": torch.fmod(x, y).item(),
                # `%` is remainder and pairs with floor, like Python's %.
                "a % b  (remainder)": torch.remainder(x, y).item(),
            }
        )
    return rows


@demo("Bitwise and logical operations")
def bitwise_and_logical(a: int = 12, b: int = 10, shift: int = 2) -> list[dict[str, Any]]:
    """Bitwise ops act on each bit of an integer; logical ops treat any nonzero value as True."""
    x, y = torch.tensor(a, dtype=torch.int8), torch.tensor(b, dtype=torch.int8)

    def bits(value: int) -> str:
        # Two's complement in 8 bits, so that negative results are readable too.
        return format(value & 0xFF, "08b")

    results = {
        "a": x,
        "b": y,
        "bitwise_and(a, b)   a & b": torch.bitwise_and(x, y),
        "bitwise_or(a, b)    a | b": torch.bitwise_or(x, y),
        "bitwise_xor(a, b)   a ^ b": torch.bitwise_xor(x, y),
        # NOT flips every bit, which in two's complement is -a - 1.
        "bitwise_not(a)      ~a": torch.bitwise_not(x),
        # Shifting left by k multiplies by 2**k; shifting right divides, keeping
        # the sign (an arithmetic shift).
        f"bitwise_left_shift(a, {shift})   a << {shift}": torch.bitwise_left_shift(x, shift),
        f"bitwise_right_shift(a, {shift})  a >> {shift}": torch.bitwise_right_shift(x, shift),
        f"bitwise_right_shift(-a, {shift})": torch.bitwise_right_shift(-x, shift),
    }
    rows = [
        {"operation": name, "value": int(value), "bits (int8)": bits(int(value))}
        for name, value in results.items()
    ]
    # Logical ops return bool and accept any dtype: nonzero counts as True.
    for name, value in {
        "logical_and(a, b)": torch.logical_and(x, y),
        "logical_or(a, 0)": torch.logical_or(x, torch.tensor(0)),
        "logical_xor(a, b)": torch.logical_xor(x, y),
        "logical_not(a)": torch.logical_not(x),
    }.items():
        rows.append({"operation": name, "value": bool(value), "bits (int8)": ""})
    return rows


@demo("Floating-point tools")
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


@demo("Fused and weighted arithmetic")
def fused_arithmetic(weight: float = 0.25) -> dict[str, Any]:
    """Functions that combine three tensors in one call: addcmul, addcdiv, lerp, softmax.

    Optimizers are written with these: one pass over memory, no temporaries.
    """
    t = torch.tensor([1.0, 2.0, 3.0])
    a = torch.tensor([2.0, 4.0, 6.0])
    b = torch.tensor([4.0, 4.0, 4.0])
    logits = torch.tensor([1.0, 2.0, 3.0])
    return {
        # t + value * a * b
        "addcmul(t, a, b, value=0.5)": torch.addcmul(t, a, b, value=0.5),
        # t + value * a / b: the shape of Adam's update, param - lr * m / sqrt(v).
        "addcdiv(t, a, b, value=0.5)": torch.addcdiv(t, a, b, value=0.5),
        # lerp(start, end, w) = start + w * (end - start): the exponential
        # moving average used for target networks and weight averaging.
        f"lerp(t, a, {weight})": torch.lerp(t, a, weight),
        "t + w * (a - t)": t + weight * (a - t),
        # clamp accepts tensors as bounds, one bound per element.
        "clamp(a, min=t, max=b)": torch.clamp(a, min=t, max=b),
        # softmax is listed with the pointwise ops but couples the elements of a
        # dimension: exponentiate, then divide by the sum.
        "softmax(logits, dim=0)": torch.softmax(logits, dim=0),
        "softmax sums to": torch.softmax(logits, dim=0).sum().item(),
        # add and sub take a scale for the second operand: t + alpha * a.
        "add(t, a, alpha=10)": torch.add(t, a, alpha=10),
    }


def _reductions() -> dict[str, Callable[[torch.Tensor, int | None, bool], Any]]:
    """label -> function(x, dim, keepdim). `dim=None` means "over all elements"."""

    def over(fn: Callable[..., Any]) -> Callable[[torch.Tensor, int | None, bool], Any]:
        # Most reductions reduce everything when called without dim.
        return lambda x, dim, keep: fn(x) if dim is None else fn(x, dim=dim, keepdim=keep)

    def values_of(fn: Callable[..., Any]) -> Callable[[torch.Tensor, int | None, bool], Any]:
        # max, min, median and mode return (values, indices) when given a dim.
        return lambda x, dim, keep: fn(x) if dim is None else fn(x, dim=dim, keepdim=keep).values

    return {
        "sum": over(torch.sum),
        "mean": over(torch.mean),
        "prod": over(torch.prod),
        "std": over(torch.std),
        "var": over(torch.var),
        "amax": over(torch.amax),
        "amin": over(torch.amin),
        "max (values)": values_of(torch.max),
        "min (values)": values_of(torch.min),
        "argmax": over(torch.argmax),
        "argmin": over(torch.argmin),
        "median (values)": values_of(torch.median),
        "mode (values)": lambda x, dim, keep: (
            torch.mode(x.flatten()).values if dim is None else torch.mode(x, dim, keep).values
        ),
        "logsumexp": lambda x, dim, keep: torch.logsumexp(
            x, dim=(0, 1) if dim is None else dim, keepdim=keep
        ),
        "all (x > 0)": lambda x, dim, keep: over(torch.all)(x > 0, dim, keep),
        "any (x > 8)": lambda x, dim, keep: over(torch.any)(x > 8, dim, keep),
        "count_nonzero (x > 4)": lambda x, dim, keep: (
            torch.count_nonzero(x > 4) if dim is None else torch.count_nonzero(x > 4, dim=dim)
        ),
        "quantile(q=0.5)": lambda x, dim, keep: (
            torch.quantile(x, 0.5) if dim is None else torch.quantile(x, 0.5, dim=dim, keepdim=keep)
        ),
    }


@demo("Reductions: dim and keepdim")
def reductions(dim: int | None = 0, keepdim: bool = False) -> dict[str, Any]:
    """Every reduction on one small matrix, along a chosen dimension.

    `dim` names the dimension that disappears. With `keepdim=True` it stays as
    size 1, so the result still broadcasts against the input (to centre rows,
    to normalise columns) without an unsqueeze.
    """
    x = torch.tensor([[1.0, 2.0, 9.0, 4.0], [5.0, 2.0, 3.0, 8.0], [5.0, 6.0, 7.0, 4.0]])

    def flat(t: torch.Tensor) -> list[Any]:
        # Rounded for display; indices and booleans are left as they are.
        values = t.flatten().tolist()
        return [round(v, 3) if isinstance(v, float) else v for v in values]

    rows = []
    for name, reduce in _reductions().items():
        result = reduce(x, dim, keepdim)
        rows.append(
            {"reduction": name, "result shape": tuple(result.shape), "result": flat(result)}
        )
    # Several reductions return more than one tensor.
    low, high = torch.aminmax(x) if dim is None else torch.aminmax(x, dim=dim, keepdim=keepdim)
    pairs = {"aminmax -> (min, max)": (low, high)}
    if dim is not None:
        best = torch.max(x, dim=dim, keepdim=keepdim)
        pairs["max(dim) -> (values, indices)"] = (best.values, best.indices)
        pairs["std_mean(dim) -> (std, mean)"] = torch.std_mean(x, dim=dim, keepdim=keepdim)
        pairs["var_mean(dim) -> (var, mean)"] = torch.var_mean(x, dim=dim, keepdim=keepdim)
    for name, (first, second) in pairs.items():
        rows.append(
            {
                "reduction": name,
                "result shape": f"{tuple(first.shape)} twice",
                "result": [flat(first), flat(second)],
            }
        )
    # What keepdim buys: subtracting the mean along either dim just works.
    centred = x - x.mean(dim=1, keepdim=True)
    return {
        "x": x,
        "dim": dim,
        "keepdim": keepdim,
        "table": rows,
        "sum over dim 0": x.sum(dim=0),
        "sum over dim 1": x.sum(dim=1),
        "x - x.mean(dim=1, keepdim=True) has row sums": centred.sum(dim=1).tolist(),
    }


@demo("Reduction details: ties, empty tensors, std correction")
def reduction_details() -> dict[str, Any]:
    """Small print that decides whether a reduction does what you meant."""
    tied = torch.tensor([1.0, 3.0, 3.0, 2.0], requires_grad=True)
    (grad_amax,) = torch.autograd.grad(torch.amax(tied), tied)
    (grad_max_dim,) = torch.autograd.grad(torch.max(tied, dim=0).values, tied)

    even = torch.tensor([1.0, 2.0, 3.0, 4.0])
    empty = torch.tensor([])
    big = torch.tensor([1000.0, 1000.0])
    a, b = torch.tensor([0.0, 0.0, 0.0]), torch.tensor([1.0, 2.0, 2.0])
    return {
        # amax shares the gradient among tied maxima; max(dim=...) gives all of
        # it to the one index it reports.
        "grad of amax([1, 3, 3, 2])": grad_amax.tolist(),
        "grad of max([1, 3, 3, 2], dim=0).values": grad_max_dim.tolist(),
        # median returns an element of the input: for an even count the lower
        # of the two middle ones, not their average as NumPy does.
        "median([1, 2, 3, 4])": torch.median(even).item(),
        "quantile([1, 2, 3, 4], 0.5)": torch.quantile(even, 0.5).item(),
        # std and var divide by n - 1 by default (the sample estimate).
        "std([1, 2, 3, 4])": round(torch.std(even).item(), 4),
        "std(..., correction=0)": round(torch.std(even, correction=0).item(), 4),
        # Reductions of nothing return the identity of their operation.
        "sum([])": empty.sum().item(),
        "prod([])": empty.prod().item(),
        "all([])": empty.all().item(),
        "any([])": empty.any().item(),
        "mean([])": empty.mean().item(),
        # logsumexp is log(sum(exp(x))) computed without overflowing.
        "logsumexp([1000, 1000])": torch.logsumexp(big, dim=0).item(),
        "log(sum(exp([1000, 1000])))": big.exp().sum().log().item(),
        # dist is the p-norm of a difference in one call.
        "dist(a, b)  (p=2)": torch.dist(a, b).item(),
        "dist(a, b, p=1)": torch.dist(a, b, p=1).item(),
        # Several dims can be reduced at once.
        "ones(2, 3, 4).sum(dim=(0, 2)).shape": tuple(torch.ones(2, 3, 4).sum(dim=(0, 2)).shape),
    }


@demo("NaN-aware reductions")
def nan_reductions() -> list[dict[str, Any]]:
    """One missing value poisons an ordinary reduction; the nan* variants skip it."""
    x = torch.tensor([1.0, torch.nan, 3.0, 2.0])
    pairs: dict[str, tuple[Any, Any]] = {
        "sum / nansum": (torch.sum(x), torch.nansum(x)),
        "mean / nanmean": (torch.mean(x), torch.nanmean(x)),
        "median / nanmedian": (torch.median(x), torch.nanmedian(x)),
        "quantile / nanquantile (q=0.5)": (torch.quantile(x, 0.5), torch.nanquantile(x, 0.5)),
        # No nanmax exists. fmax ignores a nan when the other operand is a
        # number, so reducing with it against -inf does the job.
        "amax / fmax against -inf, then amax": (
            torch.amax(x),
            torch.fmax(x, torch.tensor(-torch.inf)).amax(),
        ),
    }
    rows = [
        {"reduction": name, "plain": plain.item(), "nan-aware": aware.item()}
        for name, (plain, aware) in pairs.items()
    ]
    # Sorting places nan last, so argmax points at the nan.
    rows.append(
        {
            "reduction": "argmax / argmax of nan_to_num(x, nan=-inf)",
            "plain": torch.argmax(x).item(),
            "nan-aware": torch.argmax(torch.nan_to_num(x, nan=-torch.inf)).item(),
        }
    )
    return rows


@demo("Sorting and order statistics")
def order_statistics(k: int = 2, descending: bool = False) -> dict[str, Any]:
    """sort, argsort, topk, kthvalue, quantile and mode on one vector."""
    x = torch.tensor([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0])
    ordered = torch.sort(x, descending=descending, stable=True)
    top = torch.topk(x, k)
    bottom = torch.topk(x, k, largest=False)
    kth = torch.kthvalue(x, k)
    table = torch.tensor([[3, 1], [1, 2], [2, 0]])
    return {
        "x": x,
        # sort returns the sorted values and where each came from. stable=True
        # keeps equal elements in their original order (the two 1s here).
        "sort(x).values": ordered.values,
        "sort(x).indices": ordered.indices,
        "argsort(x) is sort(x).indices": torch.equal(
            torch.argsort(x, descending=descending, stable=True), ordered.indices
        ),
        # topk is cheaper than a full sort when k is small, and returns the
        # result sorted, largest first.
        f"topk(x, {k}).values": top.values,
        f"topk(x, {k}).indices": top.indices,
        f"topk(x, {k}, largest=False).values": bottom.values,
        # kthvalue counts from the smallest, starting at 1.
        f"kthvalue(x, {k})": (kth.values.item(), kth.indices.item()),
        # quantile interpolates between neighbours; the mode says how.
        "quantile(x, 0.4) by interpolation": {
            mode: torch.quantile(x, 0.4, interpolation=mode).item()
            for mode in ("linear", "lower", "higher", "nearest", "midpoint")
        },
        "quantile(x, [0.25, 0.5, 0.75])": torch.quantile(x, torch.tensor([0.25, 0.5, 0.75])),
        # mode is the most frequent value (the smallest one on ties).
        "mode(x)": torch.mode(x).values.item(),
        # msort sorts each column of a matrix: sort along dim 0.
        "msort([[3, 1], [1, 2], [2, 0]])": torch.msort(table),
        "msort equals sort(dim=0).values": torch.equal(
            torch.msort(table), torch.sort(table, dim=0).values
        ),
    }


@demo("Comparisons")
def comparisons() -> dict[str, Any]:
    """Elementwise comparisons, whole-tensor equality, tolerance and special values."""
    a = torch.tensor([1.0, 2.0, 3.0, torch.nan])
    b = torch.tensor([1.0, 5.0, 2.0, torch.nan])
    special = torch.tensor([1.0, torch.inf, -torch.inf, torch.nan])
    tenth = torch.tensor(0.1, dtype=torch.float64)
    return {
        # Elementwise: a bool tensor of the broadcast shape. Every comparison
        # with nan is False, except ne.
        "eq(a, b)   a == b": torch.eq(a, b).tolist(),
        "ne(a, b)   a != b": torch.ne(a, b).tolist(),
        "lt(a, b)   a < b": torch.lt(a, b).tolist(),
        "le(a, b)   a <= b": torch.le(a, b).tolist(),
        "gt(a, b)   a > b": torch.gt(a, b).tolist(),
        "ge(a, b)   a >= b": torch.ge(a, b).tolist(),
        # equal answers with one Python bool: same shape and same elements.
        "equal(a, a.clone())  (contains nan)": torch.equal(a, a.clone()),
        "equal(a[:3], a[:3].clone())": torch.equal(a[:3], a[:3].clone()),
        # Floats that should be equal rarely are: compare with a tolerance.
        "0.1 + 0.2 == 0.3  (float64)": bool(tenth + 0.2 == 0.3),
        "isclose(0.1 + 0.2, 0.3)": torch.isclose(tenth + 0.2, torch.tensor(0.3).double()).item(),
        # |a - b| <= atol + rtol * |b|; nan only matches nan with equal_nan=True.
        "isclose(a, b)": torch.isclose(a, b).tolist(),
        "isclose(a, b, equal_nan=True)": torch.isclose(a, b, equal_nan=True).tolist(),
        "allclose(a, a)": torch.allclose(a, a),
        "allclose(a, a, equal_nan=True)": torch.allclose(a, a, equal_nan=True),
        # Tests for the special values.
        "isfinite": torch.isfinite(special).tolist(),
        "isinf": torch.isinf(special).tolist(),
        "isposinf": torch.isposinf(special).tolist(),
        "isneginf": torch.isneginf(special).tolist(),
        "isnan": torch.isnan(special).tolist(),
        "isreal([1+0j, 1+1j])": torch.isreal(torch.tensor([1 + 0j, 1 + 1j])).tolist(),
        # Set membership, elementwise.
        "isin([1, 2, 3, 4], [2, 4, 6])": torch.isin(
            torch.tensor([1, 2, 3, 4]), torch.tensor([2, 4, 6])
        ).tolist(),
        # maximum/minimum propagate nan; fmax/fmin prefer the number.
        "maximum(a, b)": torch.maximum(a, b).tolist(),
        "minimum(a, b)": torch.minimum(a, b).tolist(),
        "fmax(a, [0, 0, 0, 0])": torch.fmax(a, torch.zeros(4)).tolist(),
        "fmin(a, [0, 0, 0, 0])": torch.fmin(a, torch.zeros(4)).tolist(),
        "maximum(a, [0, 0, 0, 0])": torch.maximum(a, torch.zeros(4)).tolist(),
    }


@demo("Counting: unique, bincount, histograms, bucketize")
def counting(bins: int = 5) -> dict[str, Any]:
    """Functions that answer "how many of each"."""
    labels = torch.tensor([3, 1, 3, 2, 3, 1])
    values, inverse, counts = torch.unique(labels, return_inverse=True, return_counts=True)
    runs = torch.tensor([1, 1, 2, 2, 2, 1])
    run_values, run_counts = torch.unique_consecutive(runs, return_counts=True)

    g = torch.Generator().manual_seed(0)
    samples = torch.randn(1000, generator=g)
    hist = torch.histogram(samples, bins=bins, range=(-3.0, 3.0))
    points = torch.rand(200, 2, generator=g)
    hist2d = torch.histogramdd(points, bins=[2, 3], range=[0.0, 1.0, 0.0, 1.0])

    edges = torch.tensor([1, 3, 5, 7, 9])
    queries = torch.tensor([0, 1, 4, 9, 10])
    return {
        # unique sorts its output. `inverse` maps every input element to its
        # position in the unique list: values[inverse] rebuilds the input.
        "unique(labels)": values,
        "inverse": inverse,
        "counts": counts,
        "values[inverse] == labels": torch.equal(values[inverse], labels),
        "unique(rows, dim=0)": torch.unique(torch.tensor([[1, 2], [3, 4], [1, 2]]), dim=0),
        # unique_consecutive only merges neighbours: a run-length encoding.
        "unique_consecutive([1, 1, 2, 2, 2, 1])": (run_values.tolist(), run_counts.tolist()),
        "count_nonzero(labels == 3)": torch.count_nonzero(labels == 3).item(),
        # bincount counts non-negative integers; index = value.
        "bincount(labels)": torch.bincount(labels),
        "bincount(labels, minlength=6)": torch.bincount(labels, minlength=6),
        # With weights it sums the weights per bin instead of counting.
        "bincount(labels, weights=0.5)": torch.bincount(labels, weights=torch.full((6,), 0.5)),
        # histc and histogram bin floats into equal-width bins; values outside
        # the range are ignored. histogram also returns the bin edges.
        "histc(samples, bins, -3, 3)": torch.histc(samples, bins=bins, min=-3, max=3),
        "histogram(...).hist": hist.hist,
        "histogram(...).bin_edges": hist.bin_edges,
        "histogram(density=True) integrates to": round(
            float(
                (
                    torch.histogram(samples, bins=bins, range=(-3.0, 3.0), density=True).hist
                    * (6.0 / bins)
                ).sum()
            ),
            4,
        ),
        # histogramdd bins points in several dimensions at once.
        "histogramdd(points, bins=[2, 3]).hist": hist2d.hist,
        # bucketize: which bin does each query fall in? It returns the index of
        # the first boundary >= the value (> with right=True).
        "bucketize(queries, [1, 3, 5, 7, 9])": torch.bucketize(queries, edges),
        "bucketize(..., right=True)": torch.bucketize(queries, edges, right=True),
        # searchsorted is the same search with the arguments swapped; it also
        # accepts one sorted row per query row.
        "searchsorted([1, 3, 5, 7, 9], queries)": torch.searchsorted(edges, queries),
        "searchsorted(..., side='right')": torch.searchsorted(edges, queries, side="right"),
    }


@demo("Cumulative operations and differences")
def cumulative(steps: int = 60, seed: int = 0) -> dict[str, torch.Tensor]:
    """Running sums, products and extremes along a dimension, on a random walk.

    Each output has the shape of its input: element i summarises elements 0..i.
    """
    g = torch.Generator().manual_seed(seed)
    step = torch.randn(steps, generator=g)
    walk = torch.cumsum(step, dim=0)
    growth = 1 + 0.02 * step
    return {
        "step": step,
        # cumsum integrates the steps into a path; diff undoes it.
        "cumsum(step)": walk,
        "diff(walk, prepend=0)": torch.diff(walk, prepend=torch.zeros(1)),
        # The running maximum and minimum: the envelope of the path so far.
        "cummax(walk).values": torch.cummax(walk, dim=0).values,
        "cummin(walk).values": torch.cummin(walk, dim=0).values,
        # The index of the record holder, constant between records.
        "cummax(walk).indices": torch.cummax(walk, dim=0).indices,
        # cumprod compounds per-step growth factors.
        "cumprod(1 + 0.02 * step)": torch.cumprod(growth, dim=0),
        # logcumsumexp is cumsum for probabilities kept in log space.
        "logcumsumexp(step)": torch.logcumsumexp(step, dim=0),
        "log(cumsum(exp(step)))": torch.log(torch.cumsum(torch.exp(step), dim=0)),
        # diff of order 2 is the discrete second derivative.
        "diff(walk, n=2)": torch.diff(walk, n=2),
        # gradient estimates the derivative with central differences and keeps
        # the length (one-sided at the two ends).
        "gradient(walk)": torch.gradient(walk)[0],
    }


@demo("einsum, tensordot and kron")
def einsum_table() -> list[dict[str, Any]]:
    """Index notation for sums of products, checked against the named function.

    Read `"ij,jk->ik"` as: multiply `a[i, j] * b[j, k]` and sum over every index
    that does not appear after the arrow (here `j`).
    """
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(3, 4, generator=g), torch.randn(4, 5, generator=g)
    s = torch.randn(4, 4, generator=g)
    u, v = torch.randn(4, generator=g), torch.randn(4, generator=g)
    p, q = torch.randn(2, 3, 4, generator=g), torch.randn(2, 4, 5, generator=g)
    t, t2 = torch.randn(3, 4, 5, generator=g), torch.randn(4, 5, 3, generator=g)
    cases = {
        "ij->ji": (torch.einsum("ij->ji", a), a.T, "a.T"),
        "ij->": (torch.einsum("ij->", a), a.sum(), "a.sum()"),
        "ij->j": (torch.einsum("ij->j", a), a.sum(dim=0), "a.sum(dim=0)"),
        "ii->": (torch.einsum("ii->", s), torch.trace(s), "trace(s)"),
        "ii->i": (torch.einsum("ii->i", s), torch.diagonal(s), "diagonal(s)"),
        "i,i->": (torch.einsum("i,i->", u, v), torch.dot(u, v), "dot(u, v)"),
        "i,j->ij": (torch.einsum("i,j->ij", u, v), torch.outer(u, v), "outer(u, v)"),
        "ij,j->i": (torch.einsum("ij,j->i", a, u), a @ u, "a @ u"),
        "ij,jk->ik": (torch.einsum("ij,jk->ik", a, b), a @ b, "a @ b"),
        "bij,bjk->bik": (torch.einsum("bij,bjk->bik", p, q), torch.bmm(p, q), "bmm(p, q)"),
        # An ellipsis stands for any number of leading (batch) dimensions.
        "...ij->...ji": (torch.einsum("...ij->...ji", p), p.mT, "p.mT"),
        "ij,ij->ij": (torch.einsum("ij,ij->ij", a, a), a * a, "a * a"),
        # tensordot contracts the last dims of the first with the first of the second.
        "ijk,jkl->il": (
            torch.einsum("ijk,jkl->il", t, t2),
            torch.tensordot(t, t2, dims=2),
            "tensordot(t, t2, dims=2)",
        ),
        "ijk,kl->ijl": (
            torch.einsum("ijk,kl->ijl", p, b),
            torch.tensordot(p, b, dims=([2], [0])),
            "tensordot(p, b, dims=([2], [0]))",
        ),
        # kron is the outer product laid out as one big matrix.
        "ij,kl->ikjl (reshaped)": (
            torch.einsum("ij,kl->ikjl", s[:2, :2], a[:2, :3]).reshape(4, 6),
            torch.kron(s[:2, :2], a[:2, :3]),
            "kron(s2, a2)",
        ),
    }
    return [
        {
            "einsum": expression,
            "same as": name,
            "result shape": tuple(left.shape),
            "agree": bool(torch.allclose(left, right, atol=1e-5)),
        }
        for expression, (left, right, name) in cases.items()
    ]


@demo("Grids and combinations")
def grids_and_combinations(n: int = 3) -> dict[str, Any]:
    """Build coordinate grids and enumerate pairs."""
    xs, ys = torch.arange(n), torch.arange(2) * 10
    # meshgrid has two conventions and a warning if you do not choose:
    # "ij" (matrix indexing) puts xs along rows, "xy" (plotting) along columns.
    row_ij, col_ij = torch.meshgrid(xs, ys, indexing="ij")
    x_xy, y_xy = torch.meshgrid(xs, ys, indexing="xy")
    lower = torch.tril_indices(n, n)
    upper = torch.triu_indices(n, n, offset=1)
    return {
        "meshgrid(xs, ys, indexing='ij')[0]": row_ij,
        "meshgrid(xs, ys, indexing='ij')[1]": col_ij,
        "meshgrid(xs, ys, indexing='xy')[0]": x_xy,
        "meshgrid(xs, ys, indexing='xy')[1]": y_xy,
        # Every pairing of the inputs, one row each.
        "cartesian_prod(xs, ys)": torch.cartesian_prod(xs, ys),
        # Unordered pairs of distinct elements...
        "combinations(xs, r=2)": torch.combinations(xs, r=2),
        # ...or allowing an element to pair with itself.
        "combinations(xs, r=2, with_replacement=True)": torch.combinations(
            xs, r=2, with_replacement=True
        ),
        # Row and column indices of a triangle, ready for advanced indexing.
        "tril_indices(n, n)": lower,
        "triu_indices(n, n, offset=1)": upper,
        "number of strictly upper entries": upper.shape[1],
        # vander stacks powers of x as columns: the design matrix of a polynomial fit.
        "vander([1, 2, 3], N=3)": torch.vander(torch.tensor([1, 2, 3]), N=3),
        "vander(..., increasing=True)": torch.vander(torch.tensor([1, 2, 3]), N=3, increasing=True),
    }


@demo("Triangles, diagonals and blocks")
def triangles_and_diagonals(offset: int = 0) -> dict[str, torch.Tensor]:
    """Take a matrix apart by diagonal, and build matrices from diagonals and blocks."""
    m = torch.arange(1, 17).reshape(4, 4)
    v = torch.tensor([1, 2, 3])
    return {
        "m": m,
        # tril/triu keep one triangle and zero the rest. The offset moves the
        # boundary: positive is above the main diagonal.
        f"tril(m, {offset})": torch.tril(m, offset),
        f"triu(m, {offset})": torch.triu(m, offset),
        # diagonal reads a diagonal (as a view); diag does the same for a matrix...
        f"diagonal(m, {offset})": torch.diagonal(m, offset),
        f"diag(m, {offset})": torch.diag(m, offset),
        # ...and for a vector it builds the matrix with that diagonal.
        f"diag(v, {offset})": torch.diag(v, offset),
        # diagflat flattens its input first, so it always builds a matrix.
        "diagflat([[1, 2], [3, 4]])": torch.diagflat(torch.tensor([[1, 2], [3, 4]])),
        # diag_embed treats the last dimension as a diagonal and keeps the
        # leading ones as batch: here two 3 x 3 matrices, drawn stacked.
        "diag_embed([[1, 2, 3], [4, 5, 6]])": torch.diag_embed(
            torch.tensor([[1, 2, 3], [4, 5, 6]])
        ),
        "trace(m)": torch.trace(m),
        # block_diag places matrices along the diagonal of a larger one.
        "block_diag(ones(2, 2), [[7]], v)": torch.block_diag(
            torch.ones(2, 2, dtype=torch.int64), torch.tensor([[7]]), v
        ),
    }


@demo("Statistics, distances and number theory")
def statistics_and_distances() -> dict[str, Any]:
    """The remaining "Other Operations": cov, corrcoef, cdist, cross, renorm, gcd, lcm, atleast_nd."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(200, generator=g)
    noise = torch.randn(200, generator=g)
    # cov and corrcoef expect one *row* per variable and one column per
    # observation, the transpose of the usual (samples, features) layout.
    variables = torch.stack([x, 2 * x + 0.5 * noise, noise])
    covariance = torch.cov(variables)
    correlation = torch.corrcoef(variables)

    points = torch.tensor([[0.0, 0.0], [3.0, 4.0]])
    centers = torch.tensor([[0.0, 0.0], [6.0, 8.0], [3.0, 0.0]])
    rows = torch.tensor([[3.0, 4.0], [0.3, 0.4]])
    return {
        "cov(variables).shape": tuple(covariance.shape),
        "cov diagonal (the variances)": covariance.diagonal(),
        "corrcoef(variables)": correlation,
        "cov(variables, correction=0)[0, 0] is the biased variance": torch.isclose(
            torch.cov(variables, correction=0)[0, 0], x.var(correction=0)
        ).item(),
        # cdist: all pairwise distances between two sets of points, (n, m).
        "cdist(points, centers)": torch.cdist(points, centers),
        "cdist(points, centers, p=1)": torch.cdist(points, centers, p=1),
        # cross product of 3-vectors; pass dim, the default without it is deprecated.
        "cross([1, 0, 0], [0, 1, 0], dim=-1)": torch.cross(
            torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0]), dim=-1
        ),
        # renorm rescales the slices along `dim` whose p-norm exceeds maxnorm
        # and leaves the others alone: the max-norm constraint on embeddings.
        "renorm(rows, p=2, dim=0, maxnorm=1)": torch.renorm(rows, p=2, dim=0, maxnorm=1.0),
        # Integer helpers, elementwise.
        "gcd([12, 18], [8, 27])": torch.gcd(torch.tensor([12, 18]), torch.tensor([8, 27])),
        "lcm([4, 6], [6, 8])": torch.lcm(torch.tensor([4, 6]), torch.tensor([6, 8])),
        # atleast_nd adds leading (and for 3d, trailing) dims until the rank is reached.
        "atleast_1d(scalar).shape": tuple(torch.atleast_1d(torch.tensor(1.0)).shape),
        "atleast_2d(ones(3)).shape": tuple(torch.atleast_2d(torch.ones(3)).shape),
        "atleast_3d(ones(3)).shape": tuple(torch.atleast_3d(torch.ones(3)).shape),
        "atleast_3d(ones(2, 3)).shape": tuple(torch.atleast_3d(torch.ones(2, 3)).shape),
    }
