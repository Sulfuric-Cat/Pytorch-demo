"""Second operands: scalar, scalar list, tensor list, 0-D tensor

From torch-tour core/12, Foreach operations. Runs on its own; needs torch.

Generated from src/torch_tour/core/t12_foreach.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

FE = torch.foreach


def operand_forms(alpha: float = 2.0) -> list[dict[str, Any]]:
    """The forms the second operand of a binary foreach op can take.

    A scalar is shared by every position; a list (of scalars or tensors)
    gives each position its own operand and must have the same length.
    Which forms an op accepts is listed in its docstring.
    """
    inputs = [torch.ones(2), torch.full((3,), 2.0)]
    others = [torch.tensor([10.0, 20.0]), torch.tensor([1.0, 2.0, 3.0])]
    forms: dict[str, Callable[[], tuple[torch.Tensor, ...]]] = {
        "add(inputs, 5)": lambda: FE.add(inputs, 5),
        "add(inputs, [5, 50])  (scalar list)": lambda: FE.add(inputs, [5, 50]),
        f"add(inputs, tensor list, alpha={alpha})": lambda: FE.add(inputs, others, alpha=alpha),
        # A shared 0-D tensor: pass alpha explicitly to select the Tensor
        # overload. Without it the docs say the tensor may be read back to the
        # host as a Python number (a device sync on a GPU).
        "add(inputs, tensor(5.), alpha=1)  (shared 0-D tensor)": lambda: FE.add(
            inputs, torch.tensor(5.0), alpha=1
        ),
        # alpha only exists for tensor operands, as for torch.add.
        f"add(inputs, 5, alpha={alpha})": lambda: FE.add(inputs, 5, alpha=alpha),
        # A packed 1-D tensor of per-position scalars is accepted where the
        # docs list it, e.g. the `value` of addcmul, but not as add's `other`.
        "add(inputs, tensor([5., 50.]))": lambda: FE.add(inputs, torch.tensor([5.0, 50.0])),
        "addcmul(inputs, inputs, inputs, value=tensor([5., 50.]))": lambda: FE.addcmul(
            inputs, inputs, inputs, value=torch.tensor([5.0, 50.0])
        ),
        "maximum(inputs, 1.5)": lambda: FE.maximum(inputs, 1.5),
        "pow(2.0, inputs)  (scalar base, list of exponents)": lambda: FE.pow(2.0, inputs),
        "lerp(inputs, others, 0.25)": lambda: FE.lerp(inputs, others, 0.25),
    }
    rows = []
    for form, call in forms.items():
        try:
            result: Any = [x.tolist() for x in call()]
        except (RuntimeError, TypeError) as err:
            result = f"{type(err).__name__}: " + str(err).splitlines()[0][:80]
        rows.append({"call": form, "result": str(result)})
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(operand_forms())
