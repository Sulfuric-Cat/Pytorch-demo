"""Softmax, LogSoftmax, Softmin, Softmax2d and temperature

From torch-tour core/21, Activations, normalization, dropout and linear layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t21_activations_norms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def softmax_family(temperature: float = 1.0, seed: int = 0) -> dict[str, Any]:
    """Turn scores into a distribution, and sharpen or flatten it by scaling.

    There is no temperature argument: dividing the logits by T before the
    softmax is the whole mechanism. T below 1 sharpens toward the arg-max, T
    above 1 flattens toward uniform.
    """
    logits = torch.tensor([2.0, 1.0, 0.5, 0.0, -1.0])
    scaled = logits / temperature
    soft = nn.Softmax(dim=-1)(scaled)
    log_soft = nn.LogSoftmax(dim=-1)(scaled)
    soft_min = nn.Softmin(dim=-1)(scaled)
    entropy = -(soft * log_soft).sum()

    # LogSoftmax exists because log(softmax(x)) is not safe: softmax underflows
    # to exactly 0 for a very negative logit and the log gives -inf.
    extreme = torch.tensor([0.0, -200.0])
    naive = torch.log(F.softmax(extreme, dim=-1))
    stable = F.log_softmax(extreme, dim=-1)

    # Softmax2d: softmax over the channel dimension at every pixel (C, H, W).
    image = torch.arange(12.0).view(3, 2, 2)
    per_pixel = nn.Softmax2d()(image)

    # Gumbel-softmax: a differentiable sample from the categorical distribution.
    torch.manual_seed(seed)
    sample_soft = F.gumbel_softmax(logits, tau=temperature)
    param = logits.clone().requires_grad_()
    sample_hard = F.gumbel_softmax(param, tau=temperature, hard=True)
    (sample_hard * torch.arange(5.0)).sum().backward()
    return {
        "logits": logits.tolist(),
        "distributions": {
            "softmax(logits / T)": soft.tolist(),
            "softmin(logits / T)": soft_min.tolist(),
            "gumbel_softmax sample (soft)": sample_soft.tolist(),
            "gumbel_softmax sample (hard)": sample_hard.tolist(),
        },
        "facts": {
            "sum of softmax": float(soft.sum()),
            "entropy (nats); uniform would be": (float(entropy), float(torch.tensor(5.0).log())),
            "max probability": float(soft.max()),
            "softmin(x) == softmax(-x)": bool(torch.allclose(soft_min, F.softmax(-scaled, dim=-1))),
            "F.softmin == nn.Softmin": bool(torch.equal(F.softmin(scaled, dim=-1), soft_min)),
            "log(softmax([0, -200]))": naive.tolist(),
            "log_softmax([0, -200])": stable.tolist(),
            "Softmax2d: sums over channels are 1": bool(
                torch.allclose(per_pixel.sum(dim=0), torch.ones(2, 2))
            ),
            "Softmax2d == Softmax(dim=-3)": bool(torch.equal(per_pixel, nn.Softmax(dim=-3)(image))),
            # hard=True returns an exact one-hot vector but passes the soft
            # sample's gradient (the straight-through trick).
            "hard sample is one-hot": bool(sample_hard.sum() == 1 and sample_hard.max() == 1),
            "hard sample still has a gradient": bool(param.grad.abs().sum() > 0),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(softmax_family())
