"""One call for a whole list

From torch-tour core/12, Foreach operations. Runs on its own; needs torch.

Generated from src/torch_tour/core/t12_foreach.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

FE = torch.foreach


def foreach_basics(scale: float = 3.0) -> dict[str, Any]:
    """`torch.foreach.add(inputs, other)` means `[torch.add(x, other) for x in inputs]`.

    The list may mix shapes. The result is a tuple; the in-place variants
    return the very list (or tuple) that was passed in, after changing it.
    """
    inputs = [torch.ones(2), torch.arange(3.0), torch.zeros(1, 2)]
    loop = tuple(torch.add(x, scale) for x in inputs)
    result = FE.add(inputs, scale)
    out: dict[str, Any] = {
        "inputs": [x.tolist() for x in inputs],
        "foreach.add(inputs, scale)": [x.tolist() for x in result],
        "type of the result": type(result).__name__,
        "same as the Python loop": all(
            torch.equal(a, b) for a, b in zip(loop, result, strict=True)
        ),
        "result shapes": [tuple(x.shape) for x in result],
    }
    before = [x.data_ptr() for x in inputs]
    returned = FE.mul_(inputs, scale)
    out |= {
        # In place: no new tensors, the same storage, the same list object.
        "mul_ returns the inputs list itself": returned is inputs,
        "storage unchanged by mul_": before == [x.data_ptr() for x in inputs],
        "inputs after mul_(inputs, scale)": [x.tolist() for x in inputs],
    }
    # Every required operand is positional-only and every option keyword-only,
    # so the call reads like the ordinary op and cannot silently mix them up.
    try:
        FE.add(inputs=inputs, other=1.0)  # type: ignore[call-arg]
    except TypeError as err:
        out["foreach.add(inputs=..., other=...)"] = "TypeError: " + str(err)
    for name, call in {
        "foreach.add([], 1.0)": lambda: FE.add([], 1.0),
        "foreach.add(inputs, [1.0, 2.0])  (3 tensors, 2 scalars)": lambda: FE.add(
            inputs, [1.0, 2.0]
        ),
    }.items():
        try:
            call()
        except RuntimeError as err:
            out[name] = "RuntimeError: " + str(err)
    # The private spelling is the same ATen operator and stays available.
    out["torch._foreach_add(inputs, 1.0) equals foreach.add"] = all(
        torch.equal(a, b)
        for a, b in zip(torch._foreach_add(inputs, 1.0), FE.add(inputs, 1.0), strict=True)
    )
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(foreach_basics())
