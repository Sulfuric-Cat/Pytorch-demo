"""WeightedRandomSampler against class imbalance

From torch-tour core/31, Datasets and DataLoader. Runs on its own; needs torch.

Generated from src/torch_tour/core/t31_data.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import RandomSampler, Sampler, WeightedRandomSampler


def weighted_sampler(
    counts: tuple[int, ...] = (900, 90, 10), draws: int = 1000, seed: int = 0
) -> dict[str, Any]:
    """Draw rare classes as often as common ones by giving each sample weight 1 / class count.

    The weights need not sum to one: they are relative. Sampling is with
    replacement, so the rare samples repeat many times per epoch; that is the
    price of balance (oversampling), and augmentation usually goes with it.
    """
    labels = torch.cat([torch.full((c,), k) for k, c in enumerate(counts)])
    class_count = torch.bincount(labels).float()
    # One weight per sample (not per class): every class then has the same
    # total weight, so each is drawn equally often on average.
    weights = 1.0 / class_count[labels]
    plain = RandomSampler(labels, num_samples=draws, generator=torch.Generator().manual_seed(seed))
    weighted = WeightedRandomSampler(
        weights, num_samples=draws, replacement=True, generator=torch.Generator().manual_seed(seed)
    )

    def drawn(sampler: Sampler) -> list[int]:
        return torch.bincount(labels[list(sampler)], minlength=len(counts)).tolist()

    weighted_indices = list(weighted)
    rare = [i for i in weighted_indices if labels[i] == len(counts) - 1]
    return {
        "classes": [f"class {k}" for k in range(len(counts))],
        "in the dataset": list(counts),
        "drawn by RandomSampler": drawn(plain),
        "drawn by WeightedRandomSampler": drawn(weighted),
        "weight of one sample per class": [float(1 / c) for c in counts],
        "rarest class: distinct samples drawn / draws": f"{len(set(rare))} / {len(rare)}",
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(weighted_sampler())
