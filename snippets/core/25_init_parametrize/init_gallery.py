"""Every torch.nn.init function on the same 64 x 64 weight

From torch-tour core/25, Initialization, parametrization and pruning. Runs on its own; needs torch.

Generated from src/torch_tour/core/t25_init_parametrize.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import nn


def init_gallery(fan: int = 64, seed: int = 0) -> dict[str, Any]:
    """Fill one weight matrix with each initializer and compare statistics with theory.

    All of them work in place (trailing underscore) and under no_grad, so they
    can be applied to parameters directly. Most take a `generator`, which keeps
    initialization reproducible without touching the global RNG.
    """
    g = torch.Generator().manual_seed(seed)
    gain = nn.init.calculate_gain("relu")
    # Expected standard deviation of each scheme for a square fan x fan weight.
    inits: dict[str, tuple[Callable[[torch.Tensor], Any], float | None]] = {
        "uniform_(-1, 1)": (lambda w: nn.init.uniform_(w, -1, 1, generator=g), 1 / math.sqrt(3)),
        "normal_(0, 0.02)": (lambda w: nn.init.normal_(w, 0, 0.02, generator=g), 0.02),
        "trunc_normal_(std=1, a=-2, b=2)": (
            lambda w: nn.init.trunc_normal_(w, std=1.0, a=-2.0, b=2.0, generator=g),
            # A standard normal cut at +-2 has standard deviation ~0.880.
            0.880,
        ),
        "constant_(0.5)": (lambda w: nn.init.constant_(w, 0.5), 0.0),
        "ones_": (nn.init.ones_, 0.0),
        "zeros_": (nn.init.zeros_, 0.0),
        "eye_": (nn.init.eye_, math.sqrt((fan - 1) / fan**2)),
        "xavier_uniform_": (
            lambda w: nn.init.xavier_uniform_(w, generator=g),
            math.sqrt(2 / (fan + fan)),
        ),
        "xavier_normal_": (
            lambda w: nn.init.xavier_normal_(w, generator=g),
            math.sqrt(2 / (fan + fan)),
        ),
        "kaiming_uniform_(relu)": (
            lambda w: nn.init.kaiming_uniform_(w, nonlinearity="relu", generator=g),
            gain / math.sqrt(fan),
        ),
        "kaiming_normal_(relu)": (
            lambda w: nn.init.kaiming_normal_(w, nonlinearity="relu", generator=g),
            gain / math.sqrt(fan),
        ),
        "orthogonal_": (
            lambda w: nn.init.orthogonal_(w, generator=g),
            # Rows of an orthogonal matrix have norm 1: entries average 1/fan in square.
            1 / math.sqrt(fan),
        ),
        "sparse_(sparsity=0.9, std=0.01)": (
            lambda w: nn.init.sparse_(w, sparsity=0.9, std=0.01, generator=g),
            None,
        ),
    }
    rows, samples = [], {}
    for name, (fill, expected) in inits.items():
        w = torch.empty(fan, fan)
        fill(w)
        rows.append(
            {
                "init": name,
                "mean": round(float(w.mean()), 4),
                "std": round(float(w.std()), 4),
                "expected std": round(expected, 4) if expected is not None else "-",
                "min": round(float(w.min()), 3),
                "max": round(float(w.max()), 3),
                "fraction zero": round(float((w == 0).float().mean()), 3),
            }
        )
        samples[name] = w[:12, :12].clone()
    ortho = nn.init.orthogonal_(torch.empty(fan, fan), generator=g)
    # dirac_ makes a convolution the identity: out channel i copies in channel i.
    conv = nn.Conv2d(3, 3, 3, padding=1, bias=False)
    nn.init.dirac_(conv.weight)
    image = torch.randn(1, 3, 5, 5, generator=g)
    sparse = nn.init.sparse_(torch.empty(fan, fan), sparsity=0.9, generator=g)
    gains = {
        f"calculate_gain({n!r})": round(nn.init.calculate_gain(n), 4)
        for n in ("linear", "conv2d", "sigmoid", "tanh", "relu", "selu")
    }
    gains["calculate_gain('leaky_relu', 0.2)"] = round(nn.init.calculate_gain("leaky_relu", 0.2), 4)
    return {
        "table": rows,
        "samples": samples,
        "facts": {
            "orthogonal_: W @ W.T == I": bool(
                torch.allclose(ortho @ ortho.T, torch.eye(fan), atol=1e-5)
            ),
            "dirac_: conv(x) == x": bool(torch.allclose(conv(image), image, atol=1e-6)),
            # sparse_ zeroes the same fraction of every COLUMN, not of the whole matrix.
            "sparse_: zeros per column": sorted(
                {int((sparse[:, j] == 0).sum()) for j in range(fan)}
            ),
            **gains,
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(init_gallery())
