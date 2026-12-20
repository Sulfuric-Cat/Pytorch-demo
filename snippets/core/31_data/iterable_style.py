"""An IterableDataset from scratch

From torch-tour core/31, Datasets and DataLoader. Runs on its own; needs torch.

Generated from src/torch_tour/core/t31_data.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from torch.utils.data import DataLoader, IterableDataset, get_worker_info


class CountStream(IterableDataset):
    """Iterable-style: yields the integers start..end-1 as dicts, with the worker that made them.

    With `shard=False` every worker runs the whole loop, which is the classic
    duplication bug. With `shard=True` each worker takes every
    num_workers-th number, starting at its own id.
    """

    def __init__(self, start: int = 0, end: int = 12, shard: bool = True) -> None:
        self.start, self.end, self.shard = start, end, shard

    def __iter__(self) -> Iterator[dict[str, int]]:
        info = get_worker_info()
        # None in the main process (num_workers=0); a WorkerInfo in a worker,
        # where `dataset` is this worker's own copy of the dataset object.
        worker = info.id if info is not None else -1
        step = info.num_workers if (info is not None and self.shard) else 1
        first = self.start + (info.id if (info is not None and self.shard) else 0)
        for value in range(first, self.end, step):
            yield {"value": value, "worker": worker}


def iterable_style(end: int = 10, batch_size: int = 4) -> dict[str, Any]:
    """`__iter__` is the whole contract: for streams, generators and data without random access.

    There is no index, so there is no sampler and no shuffle; the dataset
    decides the order. The DataLoader still batches what the iterator yields.
    """
    dataset = CountStream(0, end)
    loader = DataLoader(dataset, batch_size=batch_size)
    out: dict[str, Any] = {
        "batches": [b["value"].tolist() for b in loader],
        # In the main process get_worker_info() is None.
        "worker ids seen with num_workers=0": sorted(
            {w for b in loader for w in b["worker"].tolist()}
        ),
    }
    try:
        len(loader)
    except TypeError as err:
        out["len(loader)"] = f"TypeError: {err}"
    try:
        DataLoader(dataset, shuffle=True)
    except ValueError as err:
        out["shuffle=True"] = f"ValueError: {str(err).splitlines()[0]}"
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(iterable_style())
