"""Lazy modules: shapes inferred at the first call

From torch-tour core/19, Module anatomy, containers and hooks. Runs on its own; needs torch.

Generated from src/torch_tour/core/t19_module.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class LazyScale(nn.modules.lazy.LazyModuleMixin, nn.Module):
    """A custom lazy module: one learnable scale per input feature, size unknown at first."""

    # After the first call the instance turns into this class (None: stay as is).
    cls_to_become = None

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.UninitializedParameter()

    def initialize_parameters(self, x: torch.Tensor) -> None:
        # Called once, with the first input, before forward runs.
        if self.has_uninitialized_params():
            with torch.no_grad():
                self.scale.materialize((x.shape[-1],))
                self.scale.fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


def lazy_modules(in_features: int = 7, channels: int = 3) -> dict[str, Any]:
    """Lazy layers leave out the input size and fill it in from the first batch.

    Until that first call the weights do not exist, so anything that needs them
    (an optimizer built from `parameters()`, a custom init, `state_dict` loading
    of shapes) must come after a dry run with a representative input.
    """
    lazy = nn.LazyLinear(4)
    out: dict[str, Any] = {
        "before: type(layer)": type(lazy).__name__,
        "before: type(weight)": type(lazy.weight).__name__,
        "before: is_lazy(weight)": nn.parameter.is_lazy(lazy.weight),
        "before: has_uninitialized_params()": lazy.has_uninitialized_params(),
        "before: repr": repr(lazy),
    }
    try:
        lazy.weight.shape  # noqa: B018  (touching the shape of nothing is an error)
    except RuntimeError as err:
        out["before: weight.shape raises"] = str(err).split(".")[0]
    lazy(torch.zeros(2, in_features))
    # The class itself changes: after the first call it is an ordinary Linear.
    out["after: type(layer)"] = type(lazy).__name__
    out["after: weight.shape"] = tuple(lazy.weight.shape)
    out["after: is_lazy(weight)"] = nn.parameter.is_lazy(lazy.weight)

    conv = nn.LazyConv2d(8, kernel_size=3)
    conv(torch.zeros(1, channels, 16, 16))
    out["LazyConv2d -> type, weight.shape"] = (type(conv).__name__, tuple(conv.weight.shape))

    # Buffers can be lazy too: the running statistics of a lazy batch norm.
    bn = nn.LazyBatchNorm1d()
    out["LazyBatchNorm1d: running_mean is an UninitializedBuffer before"] = isinstance(
        bn.running_mean, nn.UninitializedBuffer
    )
    bn(torch.zeros(4, in_features))
    out["LazyBatchNorm1d: running_mean.shape after"] = tuple(bn.running_mean.shape)

    # A whole network of lazy layers needs one dry run to materialise everything.
    net = nn.Sequential(nn.LazyLinear(16), nn.ReLU(), nn.LazyLinear(2), LazyScale())
    out["network: uninitialized layers before"] = sum(
        isinstance(m, nn.modules.lazy.LazyModuleMixin) and m.has_uninitialized_params() for m in net
    )
    with torch.no_grad():
        net(torch.zeros(1, in_features))
    out["network: parameter shapes after one dry run"] = {
        n: tuple(p.shape) for n, p in net.named_parameters()
    }
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(lazy_modules())
