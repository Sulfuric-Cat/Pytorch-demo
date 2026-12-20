"""What 'same seed, same numbers' does and does not promise

From torch-tour core/07, Random numbers and reproducibility. Runs on its own; needs torch.

Generated from src/torch_tour/core/t07_random.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader


def reproducibility(seed: int = 0) -> dict[str, Any]:
    """The guarantees of a seeded generator, and three ways to lose them."""
    g = torch.Generator()
    draw = lambda fn, *a, **k: fn(*a, generator=g.manual_seed(seed), **k)  # noqa: E731

    whole = draw(torch.rand, 4)
    g.manual_seed(seed)
    halves = torch.cat([torch.rand(2, generator=g), torch.rand(2, generator=g)])

    # Pitfall 1: the mapping from stream to values depends on the sampler and,
    # for some samplers, on the size. On CPU randn switches to a vectorized
    # routine at 16 elements, so randn(16)[:4] is not randn(15)[:4].
    randn_15, randn_16 = draw(torch.randn, 15), draw(torch.randn, 16)

    # Pitfall 2: the order of calls. Swapping two draws swaps their values.
    g.manual_seed(seed)
    w1, _b1 = torch.rand(2, generator=g), torch.rand(2, generator=g)
    g.manual_seed(seed)
    b2, w2 = torch.rand(2, generator=g), torch.rand(2, generator=g)

    # Pitfall 3: shuffling. A DataLoader draws its permutation from the global
    # stream unless it is given its own generator; with one, the order no
    # longer depends on whatever else the program sampled before.
    data = list(range(8))
    order = lambda s: [  # noqa: E731
        int(i)
        for batch in DataLoader(
            data, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(s)
        )
        for i in batch
    ]
    return {
        "rand(4)": whole,
        "rand(2) then rand(2)": halves,
        "splitting one rand call keeps the values": bool(torch.equal(whole, halves)),
        "randn(15)[:4]": randn_15[:4],
        "randn(16)[:4]": randn_16[:4],
        "randn(15) and randn(16) start the same": bool(torch.equal(randn_15[:4], randn_16[:4])),
        "same values when the draw order is swapped": bool(torch.equal(w1, w2)),
        "the first draw got the same values either way": bool(torch.equal(w1, b2)),
        f"DataLoader order, generator seed {seed}": order(seed),
        f"DataLoader order, generator seed {seed} again": order(seed),
        f"DataLoader order, generator seed {seed + 1}": order(seed + 1),
        # Results are only promised to repeat on the same device, platform and
        # PyTorch release: CPU and CUDA generators are different algorithms.
        "numbers also depend on": "sampler, dtype, device, platform and PyTorch release",
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(reproducibility())
