"""Learnable, random, gated and in-place activations

From torch-tour core/21, Activations, normalization, dropout and linear layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t21_activations_norms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def parametric_and_inplace(channels: int = 3, seed: int = 0) -> dict[str, Any]:
    """The activations that are more than a fixed curve.

    PReLU learns its negative slope, RReLU draws a random one per element while
    training, GLU uses half of its input as a gate for the other half, and the
    trailing-underscore functions overwrite their input to save memory.
    """
    torch.manual_seed(seed)
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    out: dict[str, Any] = {}

    # PReLU: one slope for all channels by default, or one per channel.
    shared, per_channel = nn.PReLU(), nn.PReLU(num_parameters=channels)
    out["PReLU() parameters"] = shared.weight.numel()
    out[f"PReLU(num_parameters={channels}) parameters"] = per_channel.weight.numel()
    shared(x).sum().backward()
    # The slope gets a gradient like any weight: the sum of the negative inputs.
    out["d(sum PReLU(x)) / d(slope)"] = float(shared.weight.grad)

    rrelu = nn.RReLU(lower=0.1, upper=0.5)
    negatives = torch.full((6,), -1.0)
    # Training: each element gets its own slope from U(lower, upper), a
    # regularizer. Eval: the fixed mean slope, so inference is deterministic.
    out["RReLU train: -1 maps to"] = [round(v, 3) for v in rrelu(negatives).tolist()]
    out["RReLU eval: -1 maps to"] = rrelu.eval()(negatives).tolist()
    out["F.rrelu(training=True) is random too"] = bool(
        F.rrelu(negatives, 0.1, 0.5, training=True).unique().numel() > 1
    )

    # GLU halves the chosen dimension: first half * sigmoid(second half).
    pair = torch.tensor([[1.0, 2.0, 0.0, 100.0]])
    out["GLU([1, 2 | 0, 100])"] = nn.GLU(dim=-1)(pair).tolist()
    out["F.glu == GLU"] = bool(torch.equal(F.glu(pair, dim=-1), nn.GLU()(pair)))

    # In-place variants return the same tensor object they were given.
    inplace = {}
    for name, fn in (
        ("relu_", F.relu_),
        ("leaky_relu_", lambda t: F.leaky_relu_(t, 0.1)),
        ("elu_", F.elu_),
        ("hardtanh_", F.hardtanh_),
        ("threshold_", lambda t: F.threshold_(t, 0.5, 0.0)),
        ("rrelu_", lambda t: F.rrelu_(t, training=False)),
    ):
        t = x.clone()
        result = fn(t)
        inplace[f"F.{name}"] = {"same tensor": result is t, "input is now": t.tolist()}
    out["in-place functions"] = inplace
    module_input = x.clone()
    nn.ReLU(inplace=True)(module_input)
    out["nn.ReLU(inplace=True) changed its input"] = module_input.tolist()

    # The price of in-place: autograd may still need the value that was
    # overwritten. Sigmoid's backward uses its own output; ReLU in place destroys it.
    w = torch.ones(3, requires_grad=True)
    s = torch.sigmoid(w)
    F.relu_(s)
    try:
        s.sum().backward()
        out["sigmoid then relu_ then backward"] = "worked"
    except RuntimeError as err:
        out["sigmoid then relu_ then backward"] = "RuntimeError: " + str(err).split(":")[0]
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(parametric_and_inplace())
