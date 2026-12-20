"""The global generator: torch.manual_seed and friends

From torch-tour core/07, Random numbers and reproducibility. Runs on its own; needs torch.

Generated from src/torch_tour/core/t07_random.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def global_rng(seed: int = 0, n: int = 3) -> dict[str, Any]:
    """Samplers called without `generator=` read one process-wide stream.

    That is convenient and fragile: any extra random call anywhere (a new
    dropout layer, a library that samples internally) shifts every number that
    comes after it.
    """
    saved = torch.get_rng_state()
    try:
        torch.manual_seed(seed)
        a = torch.rand(n)
        b = torch.rand(n)  # continues the stream: different numbers

        torch.manual_seed(seed)
        a_again = torch.rand(n)

        # The same snapshot/rewind as Generator.get_state, for the global stream.
        snapshot = torch.get_rng_state()
        c = torch.rand(n)
        torch.set_rng_state(snapshot)
        c_again = torch.rand(n)

        # One unrelated draw in between and the "same" code gives other numbers.
        torch.manual_seed(seed)
        torch.rand(1)
        shifted = torch.rand(n)

        initial = torch.initial_seed()
        # torch.seed() reseeds from OS entropy and returns the seed it chose.
        entropy = torch.seed()
        return {
            "rand after manual_seed(seed)": a,
            "next rand": b,
            "rand after manual_seed(seed) again": a_again,
            "same seed, same numbers": bool(torch.equal(a, a_again)),
            "set_rng_state replays": bool(torch.equal(c, c_again)),
            "after one extra rand(1)": shifted,
            "extra call shifted the stream": not torch.equal(a, shifted),
            "torch.initial_seed()": initial,
            "torch.seed() returned": entropy,
            "torch.initial_seed() afterwards == that": torch.initial_seed() == entropy,
            # The global stream is this object; it can be passed as generator= too.
            "torch.default_generator.device": str(torch.default_generator.device),
        }
    finally:
        # The demo reseeded the stream every other notebook cell shares.
        torch.set_rng_state(saved)


if __name__ == "__main__":
    from pprint import pprint

    pprint(global_rng())
