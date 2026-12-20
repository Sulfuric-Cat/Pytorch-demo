"""Quasi-Monte Carlo: integration error against sample size

From torch-tour core/07, Random numbers and reproducibility. Runs on its own; needs torch.

Generated from src/torch_tour/core/t07_random.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def sobol_integration(
    max_power: int = 12, dimension: int = 5, repeats: int = 20, seed: int = 0
) -> dict[str, Any]:
    """Estimate an integral over the unit cube with 2**m points, m = 4..max_power.

    The integrand is prod(1 + (x_i - 0.5)), whose exact integral is 1. Plain
    Monte Carlo error falls like 1/sqrt(n); for a smooth integrand like this
    one scrambled Sobol falls like 1/n or faster, so the gap widens as n grows.
    """
    f = lambda x: (1 + (x - 0.5)).prod(dim=-1)  # noqa: E731
    g = torch.Generator().manual_seed(seed)
    sizes = [2**m for m in range(4, max_power + 1)]
    errors: dict[str, list[float]] = {"uniform (torch.rand)": [], "scrambled Sobol": []}
    for n in sizes:
        mc, qmc = [], []
        # Root-mean-square error over several seeds: one run would be too noisy
        # to compare the two slopes.
        for r in range(repeats):
            x = torch.rand(n, dimension, generator=g, dtype=torch.float64)
            mc.append((f(x).mean() - 1) ** 2)
            engine = torch.quasirandom.SobolEngine(dimension, scramble=True, seed=seed + r)
            q = engine.draw(n, dtype=torch.float64)
            qmc.append((f(q).mean() - 1) ** 2)
        errors["uniform (torch.rand)"].append(float(torch.stack(mc).mean().sqrt()))
        errors["scrambled Sobol"].append(float(torch.stack(qmc).mean().sqrt()))
    return {"n": sizes, "rms error": errors}


if __name__ == "__main__":
    from pprint import pprint

    pprint(sobol_integration())
