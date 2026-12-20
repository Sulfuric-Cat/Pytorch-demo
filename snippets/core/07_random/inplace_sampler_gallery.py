"""Samplers that overwrite a tensor in place

From torch-tour core/07, Random numbers and reproducibility. Runs on its own; needs torch.

Generated from src/torch_tour/core/t07_random.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import torch


def inplace_sampler_gallery(n: int = 5000, seed: int = 0) -> dict[str, torch.Tensor]:
    """Fill an existing tensor from each in-place sampler.

    These are what `torch.nn.init` uses under the hood: the tensor (often a
    parameter) keeps its shape, dtype and device, only its values change.
    """
    g = torch.Generator().manual_seed(seed)
    new = lambda: torch.empty(n)  # noqa: E731  (a fresh buffer for each sampler)
    return {
        "normal_(mean=0, std=1)": new().normal_(0.0, 1.0, generator=g),
        "uniform_(-1, 1)": new().uniform_(-1.0, 1.0, generator=g),
        "exponential_(lambd=1.5)": new().exponential_(1.5, generator=g),
        # Number of Bernoulli trials up to and including the first success: starts at 1.
        "geometric_(p=0.3)": new().geometric_(0.3, generator=g),
        # Heavy tails: single samples can be thousands of units from the median.
        "cauchy_(median=0, sigma=1)": new().cauchy_(0.0, 1.0, generator=g),
        "log_normal_(mean=0, std=0.5)": new().log_normal_(0.0, 0.5, generator=g),
        # Uniform integers in [from, to), stored in the tensor's own dtype.
        "random_(0, 10)": new().random_(0, 10, generator=g),
        "bernoulli_(p=0.7)": new().bernoulli_(0.7, generator=g),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(inplace_sampler_gallery())
