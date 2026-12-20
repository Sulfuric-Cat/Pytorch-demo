"""Sobol points versus uniform random points

From torch-tour core/07, Random numbers and reproducibility. Runs on its own; needs torch.

Generated from src/torch_tour/core/t07_random.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _l2_star_discrepancy(points: torch.Tensor) -> float:
    """Warnock's closed form for the L2-star discrepancy of points in [0, 1)^d.

    It measures how far the fraction of points inside each box anchored at the
    origin is from the box's volume, averaged over all boxes. Lower is more even.
    """
    x = points.double()
    n, d = x.shape
    term1 = 3.0**-d
    term2 = ((1 - x**2) / 2).prod(dim=1).sum() * 2 / n
    pair_max = torch.maximum(x[:, None, :], x[None, :, :])
    term3 = (1 - pair_max).prod(dim=2).sum() / n**2
    return float((term1 - term2 + term3).clamp_min(0).sqrt())


def sobol_vs_uniform(n: int = 256, scramble: bool = True, seed: int = 0) -> dict[str, Any]:
    """`n` points in the unit square from `SobolEngine` and from `torch.rand`.

    Independent uniform points clump and leave holes by chance. A Sobol sequence
    places each new point where earlier points left a gap, which is why it is
    used for hyperparameter search and numerical integration.
    """
    g = torch.Generator().manual_seed(seed)
    uniform = torch.rand(n, 2, generator=g)

    # scramble=True randomizes the sequence (keeping its evenness), which removes
    # the point at exactly (0, 0) and makes error estimates over seeds possible.
    engine = torch.quasirandom.SobolEngine(dimension=2, scramble=scramble, seed=seed)
    sobol = engine.draw(n)

    # The balance guarantee holds for the first 2**m points, so draw_base2(m)
    # is the safe way to ask for a sample size.
    engine.reset()
    base2 = engine.draw_base2(4)
    # A 4x4 grid gets exactly one of the first 16 points per cell.
    cells = (base2 * 4).long()
    per_cell = torch.bincount(cells[:, 0] * 4 + cells[:, 1], minlength=16)

    # fast_forward(k) skips k points without computing them, so parallel
    # workers can each take their own slice of one sequence.
    engine.reset()
    engine.fast_forward(n - 2)
    tail = engine.draw(2)

    grid = 8
    count = lambda p: torch.bincount(  # noqa: E731
        (p[:, 0] * grid).long() * grid + (p[:, 1] * grid).long(), minlength=grid * grid
    )
    return {
        "uniform": uniform,
        "sobol": sobol,
        "L2-star discrepancy (lower = more even)": {
            "uniform": _l2_star_discrepancy(uniform),
            "sobol": _l2_star_discrepancy(sobol),
        },
        f"empty cells of an {grid}x{grid} grid": {
            "uniform": int((count(uniform) == 0).sum()),
            "sobol": int((count(sobol) == 0).sum()),
        },
        "first 16 points: points per cell of a 4x4 grid": per_cell.tolist(),
        "fast_forward(n - 2) then draw(2) equals the last two points": bool(
            torch.equal(tail, sobol[-2:])
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(sobol_vs_uniform())
