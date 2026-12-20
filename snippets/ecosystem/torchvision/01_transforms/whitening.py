"""Whitening with LinearTransformation

From torch-tour torchvision/01, Transforms v2: geometry and color. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t01_transforms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torchvision.transforms.v2 as v2


def whitening(correlation: float = 0.8, n: int = 512, seed: int = 0) -> dict[str, Any]:
    """`LinearTransformation` multiplies flattened images by a matrix, e.g. ZCA whitening.

    Neighbouring pixels of natural images are strongly correlated. Whitening
    removes that correlation so every input direction has unit variance. The
    matrix is D x D for D = C*H*W, so this only makes sense for tiny images.
    """
    g = torch.Generator().manual_seed(seed)
    c, h, w = 1, 4, 4
    d = c * h * w
    # Images whose pixels share a common component: correlation between any
    # two pixels is about `correlation`.
    shared = torch.randn(n, 1, generator=g)
    flat = math.sqrt(correlation) * shared + math.sqrt(1 - correlation) * torch.randn(
        n, d, generator=g
    )
    mean = flat.mean(0)
    cov = torch.cov((flat - mean).T)
    evals, evecs = torch.linalg.eigh(cov)
    zca = evecs @ torch.diag(1.0 / torch.sqrt(evals + 1e-5)) @ evecs.T
    transform = v2.LinearTransformation(zca, mean)
    white = torch.stack([transform(x.view(c, h, w)).flatten() for x in flat])
    return {
        "covariance before": cov,
        "covariance after": torch.cov(white.T),
        "matrix shape (D x D)": tuple(zca.shape),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(whitening())
