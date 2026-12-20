"""MaxUnpool: put the maxima back where they came from

From torch-tour core/20, Convolution, pooling and vision layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t20_conv_layers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def max_unpool(seed: int = 0) -> dict[str, Any]:
    """`MaxPool(return_indices=True)` remembers the winners; `MaxUnpool` restores them.

    Everything that was not a maximum comes back as zero, so this is a partial
    inverse. Encoder-decoder segmentation networks (SegNet) use it to upsample
    while keeping the exact positions of the features.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(1, 10, (1, 1, 4, 4), generator=g).float()
    pool = nn.MaxPool2d(2, return_indices=True)
    pooled, indices = pool(x)
    restored = nn.MaxUnpool2d(2)(pooled, indices)

    family = {}
    trios = [
        (F.max_pool1d, nn.MaxUnpool1d, F.max_unpool1d),
        (F.max_pool2d, nn.MaxUnpool2d, F.max_unpool2d),
        (F.max_pool3d, nn.MaxUnpool3d, F.max_unpool3d),
    ]
    for dims, (pool_fn, unpool_cls, unpool_fn) in enumerate(trios, start=1):
        t = torch.rand(1, 1, *([4] * dims), generator=g)
        p, idx = pool_fn(t, 2, return_indices=True)
        by_layer = unpool_cls(2)(p, idx)
        by_fn = unpool_fn(p, idx, 2)
        family[f"MaxUnpool{dims}d: shape back, layer == functional"] = (
            tuple(by_layer.shape),
            bool(torch.equal(by_layer, by_fn)),
        )
    # A 5-wide input pools to 2 and would unpool to 4: the size is ambiguous,
    # so output_size says which of the possible inputs is meant.
    odd = torch.rand(1, 1, 5, generator=g)
    p, idx = F.max_pool1d(odd, 2, return_indices=True)
    return {
        "input": x[0, 0],
        "pooled": pooled[0, 0],
        # Indices are positions in the flattened H*W plane of each channel.
        "indices (flat positions)": indices[0, 0],
        "unpooled": restored[0, 0],
        "non-zero values kept": int((restored != 0).sum()),
        "family": family,
        "unpool of a 5-wide input without output_size": tuple(F.max_unpool1d(p, idx, 2).shape),
        "with output_size=[5]": tuple(F.max_unpool1d(p, idx, 2, output_size=[5]).shape),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(max_unpool())
