"""A first pipeline: source, map, batch, loader

From torch-tour torchdata/01, torchdata.nodes. Runs on its own; needs torchdata.

Generated from src/torch_tour/ecosystem/torchdata/t01_nodes.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torchdata.nodes as tn


def square(x: int) -> int:
    return x * x


def first_pipeline(n: int = 10, batch_size: int = 3, drop_last: bool = False) -> dict[str, Any]:
    """Nodes are chained by passing one to the next; Loader turns the chain into an iterable.

    Each node is an iterator with reset(), next() and state_dict(). The
    Loader resets the root at the start of each epoch, which resets the
    whole chain. Note that Batcher drops a short last batch by default
    (drop_last=True), unlike DataLoader.
    """
    source = tn.IterableWrapper(range(n))
    mapped = tn.Mapper(source, square)
    batched = tn.Batcher(mapped, batch_size=batch_size, drop_last=drop_last)
    loader = tn.Loader(batched)
    first, second = list(loader), list(loader)
    flat = list(
        tn.Loader(
            tn.Unbatcher(tn.Batcher(tn.IterableWrapper(range(n)), batch_size, drop_last=False))
        )
    )
    return {
        "stages": [
            "IterableWrapper(range(n))",
            "Mapper(square)",
            f"Batcher({batch_size})",
            "Loader",
        ],
        "epoch 1": first,
        "epoch 2 (the Loader resets the chain)": second,
        # Mapper is a ParallelMapper with num_workers=0: one implementation.
        "type(Mapper(...))": type(mapped).__name__,
        "Unbatcher(Batcher(...)) gives back": flat,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(first_pipeline())
