"""Gallery: every function in torch.foreach

From torch-tour core/12, Foreach operations. Runs on its own; needs torch.

Generated from src/torch_tour/core/t12_foreach.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

FE = torch.foreach


def _small_list(seed: int = 0) -> list[torch.Tensor]:
    """Three tensors of different shapes with values in (0.1, 0.9).

    That range is inside the domain of every unary function in the module
    (acos and asin need [-1, 1]; log, rsqrt and lgamma need positive input).
    """
    g = torch.Generator().manual_seed(seed)
    return [0.1 + 0.8 * torch.rand(shape, generator=g) for shape in ((3,), (2, 2), (4,))]


def _gallery_calls() -> dict[str, tuple[str, Callable[[list[torch.Tensor]], Any], Callable]]:
    """name -> (kind, foreach call on a list, reference for one tensor).

    The reference is the ordinary torch operation the docs say each foreach
    function applies at every position.
    """
    calls: dict[str, tuple[str, Callable[[list[torch.Tensor]], Any], Callable]] = {}

    # Each function is listed by name, in-place twin included (a trailing _).
    unary = """
        abs abs_ acos acos_ asin asin_ atan atan_ ceil ceil_ cos cos_ cosh cosh_
        erf erf_ erfc erfc_ exp exp_ expm1 expm1_ floor floor_ frac frac_
        lgamma lgamma_ log log_ log10 log10_ log1p log1p_ log2 log2_ neg neg_
        reciprocal reciprocal_ round round_ rsqrt rsqrt_ sigmoid sigmoid_
        sign sign_ sin sin_ sinh sinh_ sqrt sqrt_ tan tan_ tanh tanh_ trunc trunc_
    """
    for name in unary.split():
        kind = "unary, in place" if name.endswith("_") else "unary"
        op = getattr(torch, name.removesuffix("_"))
        calls[name] = (kind, lambda xs, n=name: getattr(FE, n)(xs), op)

    half = 0.5
    binary_refs = {
        "add": lambda x: torch.add(x, half),
        "sub": lambda x: torch.sub(x, half),
        "mul": lambda x: torch.mul(x, half),
        "div": lambda x: torch.div(x, half),
        "clamp_min": lambda x: torch.clamp(x, min=half),
        "clamp_max": lambda x: torch.clamp(x, max=half),
        "minimum": lambda x: torch.minimum(x, torch.tensor(half)),
        "maximum": lambda x: torch.maximum(x, torch.tensor(half)),
        "pow": lambda x: torch.pow(x, half),
    }
    binary = """
        add add_ sub sub_ mul mul_ div div_ clamp_min clamp_min_ clamp_max clamp_max_
        minimum minimum_ maximum maximum_ pow pow_
    """
    for name in binary.split():
        base = name.removesuffix("_")
        kind = "binary" if base == name else "binary, in place"
        calls[name] = (kind, lambda xs, n=name: getattr(FE, n)(xs, half), binary_refs[base])

    # The three-operand ops take lists for their tensor operands; here the
    # list is reused, so the reference uses the same tensor three times.
    pointwise_refs = {
        "addcmul": lambda x: torch.addcmul(x, x, x, value=half),
        "addcdiv": lambda x: torch.addcdiv(x, x, x, value=half),
        "lerp": lambda x: torch.lerp(x, x * 2, half),
    }
    pointwise_calls = {
        "addcmul": lambda xs, f: f(xs, xs, xs, value=half),
        "addcdiv": lambda xs, f: f(xs, xs, xs, value=half),
        "lerp": lambda xs, f: f(xs, [x * 2 for x in xs], half),
    }
    for name in ["addcmul", "addcmul_", "addcdiv", "addcdiv_", "lerp", "lerp_"]:
        base = name.removesuffix("_")
        kind = "pointwise" if base == name else "pointwise, in place"
        calls[name] = (
            kind,
            lambda xs, n=name, c=pointwise_calls[base]: c(xs, getattr(FE, n)),
            pointwise_refs[base],
        )

    calls |= {
        "max": ("reduction", lambda xs: FE.max(xs), lambda x: x.max()),
        "norm": ("reduction", lambda xs: FE.norm(xs), lambda x: torch.linalg.vector_norm(x)),
        # mm multiplies each matrix by its partner. Here each x as a row times
        # x as a column: a 1 x 1 matrix holding the sum of squares.
        "mm": (
            "matrix",
            lambda xs: FE.mm([x.reshape(1, -1) for x in xs], [x.reshape(-1, 1) for x in xs]),
            lambda x: torch.mm(x.reshape(1, -1), x.reshape(-1, 1)),
        ),
        "clone": ("copy", lambda xs: FE.clone(xs), lambda x: x.clone()),
        "copy_": (
            "copy, in place",
            lambda xs: FE.copy_(xs, [x * 0 + 7 for x in xs]),
            lambda x: x * 0 + 7,
        ),
        "zero_": ("fill, in place", lambda xs: FE.zero_(xs), torch.zeros_like),
    }
    return calls


def foreach_gallery(seed: int = 0) -> list[dict[str, Any]]:
    """Call all 90 functions of `torch.foreach.__all__` on a list of three tensors.

    Each row checks the result against a Python loop over the ordinary torch
    function, which is the definition the docs give. In-place variants work
    on a fresh copy of the list, so every row starts from the same input.
    """
    calls = _gallery_calls()
    # The module's own list decides what must be covered; the check catches
    # a function added to (or removed from) torch.foreach in a later release.
    missing = sorted(set(FE.__all__) - set(calls))
    extra = sorted(set(calls) - set(FE.__all__))
    if missing or extra:
        raise RuntimeError(f"gallery out of date: missing {missing}, unknown {extra}")
    rows = []
    for name in FE.__all__:
        kind, call, reference = calls[name]
        inputs = _small_list(seed)
        originals = [x.clone() for x in inputs]
        result = call(inputs)
        expected = [reference(x) for x in originals]
        rows.append(
            {
                "function": f"torch.foreach.{name}",
                "kind": kind,
                "result shapes": str([tuple(r.shape) for r in result]),
                # The in-place ones hand back the input list itself.
                "returns inputs": result is inputs,
                "equals the loop": all(
                    torch.allclose(r, e, equal_nan=True)
                    for r, e in zip(result, expected, strict=True)
                ),
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(foreach_gallery())
