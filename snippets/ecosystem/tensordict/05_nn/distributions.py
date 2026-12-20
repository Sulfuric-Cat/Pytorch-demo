"""The distributions and mappings in tensordict.nn

From torch-tour tensordict/05, tensordict.nn modules and distributions. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t05_nn.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict.nn as tdn
import tensordict.nn.distributions as tdd
import tensordict.nn.utils as tdn_utils
import torch


def distributions(samples: int = 2000, low: float = -0.5, high: float = 1.5) -> dict[str, Any]:
    """Distributions that torch.distributions lacks, and functions that make a scale positive.

    TruncatedNormal keeps samples in [a, b] (bounded actions), Delta puts all
    its mass on one value (a deterministic policy in a probabilistic API),
    OneHotCategorical samples one-hot vectors (discrete actions as vectors),
    and AddStateIndependentNormalScale learns one scale shared by all inputs.
    """
    g = torch.Generator().manual_seed(0)
    torch.manual_seed(0)  # the distributions' sample() uses the global generator
    trunc = tdd.TruncatedNormal(loc=torch.zeros(samples), scale=torch.ones(samples), a=low, b=high)
    t_samples = trunc.sample()
    normal = torch.randn(samples, generator=g)
    delta = tdd.Delta(torch.tensor([1.0, 2.0]))
    onehot = tdd.OneHotCategorical(logits=torch.tensor([0.0, 1.0, 2.0]))
    counts = onehot.sample((samples,)).sum(0)
    scale_head = tdd.AddStateIndependentNormalScale(scale_shape=(2,))
    loc, scale = scale_head(torch.zeros(4, 2))
    x = torch.tensor([-2.0, 0.0, 2.0])
    return {
        "TruncatedNormal samples": t_samples,
        "normal samples": normal,
        "TruncatedNormal min, max": (float(t_samples.min()), float(t_samples.max())),
        "TruncatedNormal mean (analytic)": float(trunc.mean[0]),
        "Delta.sample(), log_prob(param), log_prob(other)": (
            delta.sample().tolist(),
            float(delta.log_prob(torch.tensor([1.0, 2.0]))),
            float(delta.log_prob(torch.tensor([1.0, 2.5]))),
        ),
        "OneHotCategorical frequencies": (counts / samples).tolist(),
        "softmax of the logits": torch.softmax(torch.tensor([0.0, 1.0, 2.0]), 0).tolist(),
        "OneHotCategorical mode": onehot.mode.tolist(),
        "rand_one_hot(logits)": tdn.rand_one_hot(torch.tensor([0.0, 1.0, 2.0])).tolist(),
        "AddStateIndependentNormalScale: scale, parameters": (
            scale[0].tolist(),
            [list(p.shape) for p in scale_head.parameters()],
        ),
        # Scale mappings: each turns any real number into a valid std.
        "mappings at x = [-2, 0, 2]": {
            name: [round(v, 3) for v in tdn.mappings(name)(x).tolist()]
            for name in ("softplus", "exp", "expln", "biased_softplus_1.0", "relu")
        },
        "biased_softplus(1.0)(0)": float(tdn.biased_softplus(1.0)(torch.zeros(1))),
        "inv_softplus(1.0)": round(float(tdn.inv_softplus(torch.tensor(1.0))), 4),
        "expln(-1), expln(1)": [
            round(v, 4) for v in tdn_utils.expln(torch.tensor([-1.0, 1.0])).tolist()
        ],
        "loc unchanged": bool((loc == 0).all()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(distributions())
