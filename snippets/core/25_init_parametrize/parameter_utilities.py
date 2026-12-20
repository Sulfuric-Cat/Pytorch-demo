"""parameters_to_vector, functional_call, memory format, Flatten and Unflatten

From torch-tour core/25, Initialization, parametrization and pruning. Runs on its own; needs torch.

Generated from src/torch_tour/core/t25_init_parametrize.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import inspect
from typing import Any

import torch
from torch import nn


def parameter_utilities(seed: int = 0) -> dict[str, Any]:
    """Small helpers that come up around models.

    A flat parameter vector is what classical optimizers and some
    second-order methods want. `torch.func.functional_call` runs a module with
    substitute parameters without modifying it (the older
    `torch.nn.utils.stateless.functional_call` is deprecated in its favor).
    The memory-format converters re-lay conv weights for channels-last
    execution, and Flatten / Unflatten are the reshape layers for Sequential.
    """
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2))
    vec = nn.utils.parameters_to_vector(model.parameters())
    x = torch.randn(5, 4)
    model(x).sum().backward()
    grads = nn.utils.parameters_to_vector(p.grad for p in model.parameters())
    # One plain gradient-descent step done on the flat vector, then written back.
    nn.utils.vector_to_parameters(vec - 0.1 * grads, model.parameters())
    after = nn.utils.parameters_to_vector(model.parameters())

    zeros = {name: torch.zeros_like(p) for name, p in model.named_parameters()}
    substituted = torch.func.functional_call(model, zeros, (x,))

    convs = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.Conv2d(8, 8, 3))
    before_strides = convs[0].weight.stride()
    nn.utils.convert_conv2d_weight_memory_format(convs, torch.channels_last)
    conv3d = nn.Sequential(nn.Conv3d(2, 4, 3))
    nn.utils.convert_conv3d_weight_memory_format(conv3d, torch.channels_last_3d)

    images = torch.randn(2, 3, 4, 5)
    flat = nn.Flatten()(images)
    restored = nn.Unflatten(1, (3, 4, 5))(flat)
    stateless_doc = inspect.getdoc(nn.utils.stateless.functional_call) or ""
    return {
        "number of parameters == vector length": (
            sum(p.numel() for p in model.parameters()),
            len(vec),
        ),
        "vector_to_parameters applied the step": bool(torch.allclose(after, vec - 0.1 * grads)),
        "functional_call with zero params: output": substituted.tolist()[0],
        "... model's own weights untouched": bool(
            torch.equal(nn.utils.parameters_to_vector(model.parameters()), after)
        ),
        "stateless.functional_call deprecated": "deprecated" in stateless_doc,
        "conv weight strides before": before_strides,
        "conv weight strides after channels_last": convs[0].weight.stride(),
        "both convs converted": all(
            c.weight.is_contiguous(memory_format=torch.channels_last) for c in (convs[0], convs[2])
        ),
        "conv3d weight is channels_last_3d": conv3d[0].weight.is_contiguous(
            memory_format=torch.channels_last_3d
        ),
        "Flatten() (start_dim=1): (2, 3, 4, 5) ->": tuple(flat.shape),
        "Flatten(0, 1): ->": tuple(nn.Flatten(0, 1)(images).shape),
        "Unflatten(1, (3, 4, 5)) restores": bool(torch.equal(restored, images)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(parameter_utilities())
