"""multinomial and randperm: sampling indices

From torch-tour core/07, Random numbers and reproducibility. Runs on its own; needs torch.

Generated from src/torch_tour/core/t07_random.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def index_sampling(
    num_samples: int = 2, replacement: bool = False, seed: int = 0, trials: int = 2000
) -> dict[str, Any]:
    """Draw category indices with and without replacement.

    This is how a language model picks its next token (one draw from the
    predicted probabilities) and how samplers pick data points.
    """
    g = torch.Generator().manual_seed(seed)
    probs = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.0])
    one_draw = torch.multinomial(probs, num_samples, replacement=replacement, generator=g)

    # Repeating the draw many times shows the frequencies. A 2-D input is a
    # batch of distributions, so all trials are one call.
    batch = torch.multinomial(
        probs.expand(trials, -1), num_samples, replacement=replacement, generator=g
    )
    first_pick = torch.bincount(batch[:, 0], minlength=len(probs)) / trials
    any_pick = torch.bincount(batch.flatten(), minlength=len(probs)) / batch.numel()

    # The docs require num_samples <= number of non-zero entries when drawing
    # without replacement. This build does not check that: asking for 5 of the
    # 4 possible categories returns the zero-probability index as the last pick.
    too_many = torch.multinomial(probs, 5, replacement=False, generator=g)
    return {
        "probs": probs,
        "one draw": one_draw,
        "has duplicates": one_draw.unique().numel() < one_draw.numel(),
        # The first pick always follows probs.
        "frequency of each index as first pick": first_pick,
        # Without replacement later picks are forced towards the rarer
        # categories, so overall frequencies are flatter than probs.
        "frequency over all picks": any_pick,
        "index 4 (probability 0) ever drawn": bool((batch == 4).any()),
        "5 draws without replacement from 4 possible": too_many,
        "randperm(8)": torch.randperm(8, generator=g),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(index_sampling())
