"""Map-style datasets and samplers as sources

From torch-tour torchdata/01, torchdata.nodes. Runs on its own; needs torch, torchdata.

Generated from src/torch_tour/ecosystem/torchdata/t01_nodes.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchdata.nodes as tn
from torch.utils.data import RandomSampler


def map_style_sources(n: int = 6, seed: int = 0, epochs: int = 2) -> dict[str, Any]:
    """MapStyleWrapper reads dataset[i] for each index a sampler yields.

    SamplerWrapper turns a sampler into a node and calls set_epoch on it at
    every new epoch (when the sampler has it), as distributed samplers need.
    The random sampler gets its own generator, so the order is reproducible
    without touching the global seed.
    """
    dataset = [f"item{i}" for i in range(n)]
    sampler = RandomSampler(range(n), generator=torch.Generator().manual_seed(seed))
    # The Loader resets the chain each epoch; the sampler then draws a new order
    # from its generator, which carries on from where the last epoch left it.
    loader = tn.Loader(tn.MapStyleWrapper(dataset, sampler))
    orders = [list(loader) for _ in range(epochs)]
    indices = tn.Loader(
        tn.SamplerWrapper(RandomSampler(range(n), generator=torch.Generator().manual_seed(seed)))
    )
    return {
        "epochs (MapStyleWrapper)": orders,
        "every item once per epoch": all(sorted(o) == sorted(dataset) for o in orders),
        "MapStyleWrapper returns a": type(tn.MapStyleWrapper(dataset, sampler)).__name__,
        "SamplerWrapper yields indices": [list(indices) for _ in range(epochs)],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(map_style_sources())
