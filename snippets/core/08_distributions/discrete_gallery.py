"""Gallery: discrete distributions

From torch-tour core/08, Probability distributions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t08_distributions.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributions as D


def _try(compute) -> Any:
    """Value of a distribution property, or "n/a" where the class does not define it."""
    try:
        value = compute()
    except NotImplementedError:
        return "n/a"
    if isinstance(value, torch.Tensor):
        value = value.detach()
        return round(value.item(), 4) if value.numel() == 1 else value
    return value


def _describe(dist: D.Distribution) -> dict[str, Any]:
    """The facts worth knowing about any distribution object, as one table row."""
    return {
        "built as": repr(dist),
        "support": repr(dist.support),
        "batch_shape": tuple(dist.batch_shape),
        "event_shape": tuple(dist.event_shape),
        "has_rsample": dist.has_rsample,
        "exponential family": isinstance(dist, D.ExponentialFamily),
        "mean": _try(lambda: dist.mean),
        "variance": _try(lambda: dist.variance),
        "mode": _try(lambda: dist.mode),
        "entropy": _try(dist.entropy),
    }


def discrete_gallery(n: int = 2000, seed: int = 0) -> dict[str, dict[str, Any]]:
    """Probability mass from `log_prob` next to the frequencies of `n` samples."""
    torch.manual_seed(seed)
    probs = torch.tensor([0.1, 0.2, 0.3, 0.4])
    # (distribution, largest value shown). Geometric, NegativeBinomial and
    # Poisson have no upper bound, so their tail is cut for the plot.
    specs: list[tuple[D.Distribution, int]] = [
        (D.Bernoulli(probs=0.3), 1),
        (D.Binomial(total_count=10, probs=0.3), 10),
        # Number of failures before the first success: starts at 0, unlike
        # Tensor.geometric_ (core/07), which counts trials and starts at 1.
        (D.Geometric(probs=0.3), 14),
        (D.NegativeBinomial(total_count=5, probs=0.4), 14),
        (D.Poisson(rate=4.0), 12),
        (D.Categorical(probs=probs), 3),
    ]
    gallery = {}
    for dist, top in specs:
        k = torch.arange(top + 1.0)
        samples = dist.sample((n,)).float()
        gallery[type(dist).__name__] = {
            "kind": "mass",
            "x": k,
            "mass": dist.log_prob(k).exp(),
            "frequency": torch.bincount(samples.long(), minlength=top + 1)[: top + 1] / n,
            "samples": samples,
            "info": _describe(dist),
        }
    return gallery


if __name__ == "__main__":
    from pprint import pprint

    pprint(discrete_gallery())
