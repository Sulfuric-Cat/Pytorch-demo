"""ProductBaselines: sample baselines from a Cartesian product

From torch-tour captum/03, NoiseTunnel, baselines and visualization. Runs on its own; needs captum.

Generated from src/torch_tour/ecosystem/captum/t03_noise_visualization.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

import captum.attr as attr


def product_baselines(n_draws: int = 600, seed: int = 0) -> dict[str, Any]:
    """Draw baseline combinations, as LLMAttribution does for template inputs.

    Each feature has a list of plausible replacement values; a tuple key ties
    features that must change together (a city and its country). Every call
    returns one random combination, so averaging over draws (`num_trials` in
    LLMAttribution) marginalises over the baselines. captum/07 uses it.
    """
    baselines = attr.ProductBaselines(
        {
            "name": ["Alice", "Bob", "Chen"],
            ("city", "country"): [("Paris", "France"), ("Lima", "Peru")],
        }
    )
    # ProductBaselines draws with Python's global `random` module; its state
    # is saved and restored so the demo leaves other code's randomness alone.
    state = random.getstate()
    try:
        random.seed(seed)
        draws = [baselines() for _ in range(n_draws)]
    finally:
        random.setstate(state)
    combos = Counter(f"{d['name']} / {d['city']} / {d['country']}" for d in draws)
    return {
        "first draw": draws[0],
        "combinations": dict(sorted(combos.items())),
        "distinct combinations": len(combos),
        "expected": 3 * 2,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(product_baselines())
