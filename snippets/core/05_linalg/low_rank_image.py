"""Low-rank approximation of an image

From torch-tour core/05, Linear algebra. Runs on its own; needs torch.

Generated from src/torch_tour/core/t05_linalg.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

LA = torch.linalg


def _test_image(size: int) -> torch.Tensor:
    """A synthetic image whose parts need very different ranks."""
    axis = torch.linspace(-1, 1, size, dtype=torch.float64)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    # A smooth separable wave: exactly rank 1.
    image = 0.3 * torch.sin(3 * x) * torch.cos(2 * y)
    # An axis-aligned rectangle: also rank 1.
    image += 0.8 * ((x.abs() < 0.25) & (y > 0.2) & (y < 0.8))
    # A disc: its curved edge needs many rank-1 terms.
    image += 0.9 * (((x + 0.45) ** 2 + (y + 0.4) ** 2) < 0.12)
    # A diagonal stripe: the worst case for a row-times-column expansion.
    image += 0.7 * ((x - y - 0.9).abs() < 0.08)
    return image


def low_rank_image(rank: int = 8, size: int = 64) -> dict[str, Any]:
    """Keep the `rank` largest singular values of an image and drop the rest.

    The truncated SVD is the best approximation of that rank in the Frobenius
    norm (Eckart-Young), and its error is exactly the energy of the discarded
    singular values.
    """
    image = _test_image(size)
    u, s, vh = LA.svd(image, full_matrices=False)
    k = max(1, min(rank, size))
    # Scale the kept columns of U by their singular values, then recombine.
    approximation = (u[:, :k] * s[:k]) @ vh[:k]
    error = (LA.matrix_norm(image - approximation) / LA.matrix_norm(image)).item()
    return {
        "image": image,
        "approximation": approximation,
        "difference": image - approximation,
        "singular values": s,
        "rank": k,
        "relative error": error,
        "predicted from the dropped singular values": (
            s[k:].square().sum().sqrt() / s.square().sum().sqrt()
        ).item(),
        # Storing U_k, s_k and V_k instead of the pixels.
        "numbers stored / pixels": k * (2 * size + 1) / size**2,
        "numerical rank of the image": LA.matrix_rank(image).item(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(low_rank_image())
