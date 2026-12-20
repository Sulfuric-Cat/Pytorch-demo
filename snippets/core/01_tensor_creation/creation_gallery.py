"""Creation ops

From torch-tour core/01, Tensor creation, dtypes and devices. Runs on its own; needs torch.

Generated from src/torch_tour/core/t01_tensor_creation.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import torch


def creation_gallery(n: int = 5, seed: int = 0) -> dict[str, torch.Tensor]:
    """One tensor per family of creation function, all of size about `n`."""
    # A local generator makes the result reproducible without touching global state.
    g = torch.Generator().manual_seed(seed)
    base = torch.arange(n * n, dtype=torch.float32).reshape(n, n)
    return {
        # --- from a shape and a fill rule ---
        "zeros(n, n)": torch.zeros(n, n),
        "ones(n, n)": torch.ones(n, n),
        "full((n, n), 7.0)": torch.full((n, n), 7.0),
        "eye(n)": torch.eye(n),
        # --- from a range ---
        # arange excludes the end, like Python's range; linspace includes it.
        "arange(0, n)": torch.arange(0, n),
        "linspace(0, 1, n)": torch.linspace(0, 1, n),
        "logspace(0, 3, n)": torch.logspace(0, 3, n),
        # --- random ---
        "rand(n, n)  uniform [0, 1)": torch.rand(n, n, generator=g),
        "randn(n, n)  normal": torch.randn(n, n, generator=g),
        "randint(0, 10, (n, n))": torch.randint(0, 10, (n, n), generator=g),
        # --- from another tensor: same dtype and device unless you say otherwise ---
        "zeros_like(base)": torch.zeros_like(base),
        "base.new_zeros(2, n)": base.new_zeros(2, n),
        "base.tril()": base.tril(),
        # --- complex, from two real tensors ---
        "complex(re, im).abs()": torch.complex(
            torch.ones(n), torch.arange(n, dtype=torch.float32)
        ).abs(),
        "polar(r, theta).real": torch.polar(torch.ones(n), torch.linspace(0, torch.pi, n)).real,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(creation_gallery())
