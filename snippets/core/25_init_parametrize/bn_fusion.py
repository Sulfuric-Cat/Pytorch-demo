"""Fusing batch norm into the preceding conv or linear layer

From torch-tour core/25, Initialization, parametrization and pruning. Runs on its own; needs torch.

Generated from src/torch_tour/core/t25_init_parametrize.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def bn_fusion(seed: int = 0) -> dict[str, Any]:
    """In eval mode a BatchNorm is a fixed per-channel affine map, so it can be
    folded into the weights and bias of the layer before it.

    The fused layer computes the same output with one op instead of two. It is
    only valid in eval mode, where batch norm uses its running statistics;
    in training mode it normalizes with the batch's own statistics.
    """
    torch.manual_seed(seed)
    # A conv without bias, as usual before batch norm (the norm's beta replaces it).
    conv, bn = nn.Conv2d(3, 8, 3, bias=False), nn.BatchNorm2d(8)
    linear, bn1d = nn.Linear(6, 5), nn.BatchNorm1d(5)
    # Non-trivial running statistics and affine parameters, as after training.
    with torch.no_grad():
        for norm in (bn, bn1d):
            norm.running_mean.uniform_(-1, 1)
            norm.running_var.uniform_(0.5, 2)
            norm.weight.uniform_(0.5, 1.5)
            norm.bias.uniform_(-0.5, 0.5)
    for module in (conv, bn, linear, bn1d):
        module.eval()
    image, features = torch.randn(2, 3, 7, 7), torch.randn(4, 6)
    with torch.no_grad():
        fused_conv = nn.utils.fuse_conv_bn_eval(conv, bn)
        fused_linear = nn.utils.fuse_linear_bn_eval(linear, bn1d)
        w, b = nn.utils.fuse_conv_bn_weights(
            conv.weight, conv.bias, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias
        )
        lw, lb = nn.utils.fuse_linear_bn_weights(
            linear.weight,
            linear.bias,
            bn1d.running_mean,
            bn1d.running_var,
            bn1d.eps,
            bn1d.weight,
            bn1d.bias,
        )
        conv_equal = torch.allclose(fused_conv(image), bn(conv(image)), atol=1e-5)
        linear_equal = torch.allclose(fused_linear(features), bn1d(linear(features)), atol=1e-5)
        weights_equal = torch.allclose(F.conv2d(image, w, b), fused_conv(image), atol=1e-6)
        linear_weights_equal = torch.allclose(F.linear(features, lw, lb), fused_linear(features))
    conv.train()
    try:
        nn.utils.fuse_conv_bn_eval(conv, bn)
        training_mode = "allowed"
    except AssertionError as err:
        training_mode = f"AssertionError: {err}"
    # Per channel: scale = gamma / sqrt(var + eps); w' = w * scale; b' = (b - mean) * scale + beta.
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return {
        "conv + bn == fused conv": conv_equal,
        "linear + bn == fused linear": linear_equal,
        "fuse_conv_bn_weights gives the same conv": weights_equal,
        "fuse_linear_bn_weights gives the same linear": linear_weights_equal,
        "fused weight == w * gamma / sqrt(var + eps)": bool(
            torch.allclose(w, conv.weight * scale.view(-1, 1, 1, 1), atol=1e-6)
        )
        and bool(
            # With no conv bias, b' = beta - mean * scale.
            torch.allclose(b, bn.bias - bn.running_mean * scale, atol=1e-6)
        ),
        "modules before / after": (2, 1),
        "conv had a bias / fused conv has a bias": (
            conv.bias is not None,
            fused_conv.bias is not None,
        ),
        "fusing a module in training mode": training_mode,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(bn_fusion())
