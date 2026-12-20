"""Shapes, stacks, modules and FLOPs per operator

From torch-tour core/39, Profiler. Runs on its own; needs torch.

Generated from src/torch_tour/core/t39_profiler.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile


def _cnn(width: int = 8) -> nn.Sequential:
    """A CNN small enough to profile in milliseconds, with one layer of each common kind."""
    return nn.Sequential(
        nn.Conv2d(3, width, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(width, 2 * width, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(2 * width, 10),
    )


def _ms(microseconds: float) -> float:
    return round(microseconds / 1000, 4)


def shapes_stacks_flops(batch: int = 8, size: int = 32) -> dict[str, Any]:
    """The optional recorders: input shapes, Python call stacks and FLOP estimates.

    Each one adds overhead, so they are off by default; switch them on when the
    plain table does not tell you which call site or which shape is the slow one.
    """
    model = _cnn()
    x = torch.randn(batch, 3, size, size)
    model(x)

    with profile(
        activities=[ProfilerActivity.CPU], record_shapes=True, with_stack=True, with_flops=True
    ) as prof:
        model(x)

    # The same operator can be fast for one shape and slow for another; grouping
    # by input shape keeps those cases apart instead of averaging them.
    by_shape = [
        {"name": e.key, "input shapes": str(e.input_shapes), "calls": e.count}
        for e in prof.key_averages(group_by_input_shape=True)
        if e.key == "aten::conv2d"
    ]
    # with_stack records the Python calls as events of their own, so the call
    # stack of an operator is the chain of its parents.
    stack, parent = [], next(e for e in prof.events() if e.name == "aten::conv2d").cpu_parent
    while parent is not None:
        stack.append(parent.name)
        parent = parent.cpu_parent
    # Among those Python events is one per nn.Module call: time per layer, which
    # the operator table cannot give because both convolutions share one name.
    per_module = [
        {"module": e.name.removeprefix("nn.Module: "), "total CPU ms": _ms(e.cpu_time_total)}
        for e in prof.events()
        if e.name.startswith("nn.Module: ")
    ]

    # with_modules is deprecated: it only ever recorded TorchScript modules. The
    # replacement is with_stack=True, as used above.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with profile(activities=[ProfilerActivity.CPU], with_modules=True):
            pass
    return {
        "conv2d grouped by input shape": by_shape,
        "python stack of the first conv2d (innermost first)": stack,
        "time per module": per_module,
        # The profiler only knows formulas for matrix multiplication and 2-D
        # convolution; every other operator reports no FLOPs here.
        "flops by operator (with_flops)": {e.key: e.flops for e in prof.key_averages() if e.flops},
        "with_modules=True warns": (
            f"{caught[0].category.__name__}: {str(caught[0].message)[:60]}"
            if caught
            else "no warning"
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(shapes_stacks_flops())
