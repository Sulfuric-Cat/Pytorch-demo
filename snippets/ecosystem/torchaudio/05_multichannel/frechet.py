"""Fréchet distance between Gaussians

From torch-tour torchaudio/05, Multi-channel processing and metrics. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t05_multichannel.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchaudio.functional as F


def frechet(
    shift: float = 1.0, scale: float = 1.0, dim: int = 8, samples: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """The distance behind FAD (audio) and FID (images): fit a Gaussian to each
    set of embeddings and compare means and covariances.

    Two samples from the same distribution give a small positive value, not
    zero, because the means and covariances are estimated from finite data.
    The data is float64 because the matrix square root inside is sensitive
    to rounding.
    """
    g = torch.Generator().manual_seed(seed)
    real = torch.randn(samples, dim, generator=g, dtype=torch.float64)
    same = torch.randn(samples, dim, generator=g, dtype=torch.float64)
    fake = torch.randn(samples, dim, generator=g, dtype=torch.float64) * scale + shift

    def stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return x.mean(0), torch.cov(x.T)

    mu_r, sigma_r = stats(real)
    curve_shifts = torch.linspace(0, 2, 9)
    curve = [float(F.frechet_distance(mu_r, sigma_r, *stats(same + s))) for s in curve_shifts]
    return {
        "same distribution": round(float(F.frechet_distance(mu_r, sigma_r, *stats(same))), 4),
        f"shifted by {shift}, scaled by {scale}": round(
            float(F.frechet_distance(mu_r, sigma_r, *stats(fake))), 4
        ),
        # For identity covariances the formula gives |shift|^2 * dim + dim * (scale - 1)^2.
        "closed form for these Gaussians": round(dim * shift**2 + dim * (scale - 1) ** 2, 4),
        "curve shifts": curve_shifts,
        "curve": curve,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(frechet())
