"""What an inference tensor refuses to do

From torch-tour core/14, Autograd mechanics and the graph. Runs on its own; needs torch.

Generated from src/torch_tour/core/t14_autograd.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def inference_tensor_limits() -> dict[str, Any]:
    """The restrictions that pay for inference_mode's speed, with the real messages.

    A tensor created under inference_mode has no version counter, so autograd
    could not notice if it were changed after being saved for backward. Torch
    therefore refuses every use where that could matter.
    """
    with torch.inference_mode():
        frozen = torch.ones(3)
    w = torch.ones(3, requires_grad=True)
    errors = {
        "use in a recorded operation: (w * frozen)": _error(lambda: w * frozen),
        "in-place update outside inference mode: frozen.add_(1)": _error(lambda: frozen.add_(1)),
        "frozen.requires_grad_()": _error(lambda: frozen.requires_grad_()),
        "frozen._version": _error(lambda: frozen._version),
    }
    # The way out named by the messages: a clone made outside is a normal tensor.
    normal = frozen.clone()
    (w * normal).sum().backward()
    with torch.no_grad():
        plain = torch.ones(3)
    return {
        "errors": errors,
        "frozen.is_inference()": frozen.is_inference(),
        "frozen.clone().is_inference()": normal.is_inference(),
        "gradient through the clone": w.grad,
        # no_grad results are ordinary tensors and may be used in a graph later.
        "a no_grad result is an inference tensor": plain.is_inference(),
        "(w * no_grad_result).requires_grad": (w * plain).requires_grad,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(inference_tensor_limits())
