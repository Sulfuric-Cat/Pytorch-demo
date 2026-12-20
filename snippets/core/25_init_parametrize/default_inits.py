"""Default initialization of Linear and Conv2d, and skip_init

From torch-tour core/25, Initialization, parametrization and pruning. Runs on its own; needs torch.

Generated from src/torch_tour/core/t25_init_parametrize.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
from torch import nn


def default_inits(in_features: int = 64, seed: int = 0) -> dict[str, Any]:
    """What a freshly built layer contains, and how to avoid paying for it.

    Linear and ConvNd call `kaiming_uniform_(weight, a=sqrt(5))`, which works
    out to U(-1/sqrt(fan_in), 1/sqrt(fan_in)), and draw the bias from the same
    range. `skip_init` builds a module without running that initialization
    (its memory is left uninitialized), for when you overwrite it anyway.
    """
    torch.manual_seed(seed)
    linear = nn.Linear(in_features, 32).requires_grad_(False)
    conv = nn.Conv2d(in_features // 8, 16, 3).requires_grad_(False)
    conv_fan_in = conv.in_channels * 3 * 3
    bound_linear, bound_conv = 1 / math.sqrt(in_features), 1 / math.sqrt(conv_fan_in)
    with torch.no_grad():
        linear_copy = copy.deepcopy(linear)
        linear_copy.weight.fill_(5.0)
    # reset_parameters is what __init__ calls; calling it again re-draws the default.
    linear_copy.reset_parameters()
    reset_ok = bool(linear_copy.weight.abs().max() <= bound_linear)
    fresh = nn.utils.skip_init(nn.Linear, in_features, 32)
    # Typical use: skip the default, then run the init you really want.
    nn.init.orthogonal_(fresh.weight)
    nn.init.zeros_(fresh.bias)
    return {
        "Linear weight bound 1/sqrt(fan_in)": round(bound_linear, 4),
        "Linear max |weight|": round(float(linear.weight.abs().max()), 4),
        "Linear weight std (expected bound/sqrt(3))": (
            round(float(linear.weight.std()), 4),
            round(bound_linear / math.sqrt(3), 4),
        ),
        "Linear max |bias|": round(float(linear.bias.abs().max()), 4),
        "Conv2d fan_in = in_channels x kH x kW": conv_fan_in,
        "Conv2d max |weight| <= 1/sqrt(fan_in)": bool(conv.weight.abs().max() <= bound_conv),
        "skip_init module type": type(fresh).__name__,
        "after orthogonal_ init: W W^T == I": bool(
            torch.allclose(fresh.weight @ fresh.weight.T, torch.eye(32), atol=1e-5)
        ),
        "after weight.fill_(5) and reset_parameters(): max |weight| <= bound": reset_ok,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(default_inits())
