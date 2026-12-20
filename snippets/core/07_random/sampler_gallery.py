"""Samplers that create a tensor

From torch-tour core/07, Random numbers and reproducibility. Runs on its own; needs torch.

Generated from src/torch_tour/core/t07_random.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import torch


def sampler_gallery(n: int = 5000, seed: int = 0) -> dict[str, torch.Tensor]:
    """Draw `n` numbers from every function in "Random sampling" that returns a new tensor."""
    g = torch.Generator().manual_seed(seed)
    like = torch.empty(n)
    # Three categories with unequal weights; multinomial normalizes them itself.
    weights = torch.tensor([1.0, 3.0, 6.0])
    return {
        "rand(n)  uniform on [0, 1)": torch.rand(n, generator=g),
        # The *_like functions copy shape, dtype and device from a tensor.
        "rand_like(x)": torch.rand_like(like, generator=g),
        "randn(n)  normal(0, 1)": torch.randn(n, generator=g),
        "randn_like(x)": torch.randn_like(like, generator=g),
        # The upper bound is exclusive, as with Python's range.
        "randint(0, 10, (n,))": torch.randint(0, 10, (n,), generator=g).float(),
        "randint_like(x, 10)": torch.randint_like(like, 10, generator=g),
        # A permutation holds every integer once, so its histogram is exactly flat.
        "randperm(n)": torch.randperm(n, generator=g).float(),
        "normal(2.0, 0.5, (n,))": torch.normal(2.0, 0.5, (n,), generator=g),
        # mean and std may be tensors: one distribution per element.
        "normal(means, stds)  two halves": torch.normal(
            torch.cat([torch.full((n // 2,), -2.0), torch.full((n - n // 2,), 2.0)]),
            torch.cat([torch.full((n // 2,), 0.3), torch.full((n - n // 2,), 1.0)]),
            generator=g,
        ),
        # The input holds one probability per output element.
        "bernoulli(p=0.3)": torch.bernoulli(torch.full((n,), 0.3), generator=g),
        "multinomial(weights 1:3:6)": torch.multinomial(
            weights, n, replacement=True, generator=g
        ).float(),
        "poisson(rate=4)": torch.poisson(torch.full((n,), 4.0), generator=g),
        "binomial(count=10, prob=0.3)": torch.binomial(
            torch.full((n,), 10.0), torch.full((n,), 0.3), generator=g
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(sampler_gallery())
