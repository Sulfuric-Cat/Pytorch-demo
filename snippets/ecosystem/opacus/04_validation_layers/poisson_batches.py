"""Poisson sampling: the batch size is random

From torch-tour opacus/04, Validation, DP layers and memory. Runs on its own; needs opacus, torch.

Generated from src/torch_tour/ecosystem/opacus/t04_validation_layers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import opacus.data_loader as data_loader
import opacus.utils.uniform_sampler as uniform_sampler
import torch
from torch.utils.data import DataLoader, TensorDataset


def poisson_batches(sample_rate: float = 0.01, n: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Each example joins each batch independently with probability q.

    DPDataLoader.from_data_loader turns an ordinary loader into one that
    samples like this (q = batch_size / N), through the batch sampler
    UniformWithReplacementSampler. Batch sizes then follow a Binomial(N, q)
    distribution, an epoch has 1/q batches, and an empty batch is possible.
    The accountant's guarantee assumes exactly this sampling.
    """
    dataset = TensorDataset(torch.randn(n, 2), torch.zeros(n, dtype=torch.long))
    # The ordinary loader's batch size only sets the sample rate q = B / N.
    ordinary = DataLoader(dataset, batch_size=int(sample_rate * n))
    private = data_loader.DPDataLoader.from_data_loader(
        ordinary, generator=torch.Generator().manual_seed(seed)
    )
    sizes = [len(xb) for xb, _ in private]
    sampler = uniform_sampler.UniformWithReplacementSampler(
        num_samples=n, sample_rate=sample_rate, generator=torch.Generator().manual_seed(seed + 1)
    )
    sampler_sizes = [len(batch) for batch in sampler]
    mean = n * sample_rate
    return {
        "DPDataLoader batch sizes": sizes,
        "sampler batch sizes": sampler_sizes,
        "batches per epoch": len(sizes),
        "sample_rate": private.sample_rate,
        "mean batch size": sum(sizes) / len(sizes),
        "expected mean (N q)": mean,
        "expected std (sqrt(N q (1 - q)))": (n * sample_rate * (1 - sample_rate)) ** 0.5,
        "empty batches": sizes.count(0),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(poisson_batches())
