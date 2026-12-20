"""IterableDataset with workers: duplicated data, and the fix

From torch-tour core/31, Datasets and DataLoader. Runs on its own; needs torch.

Generated from src/torch_tour/core/t31_data.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import multiprocessing
from collections import Counter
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


def _context(name: str) -> Any:
    """The multiprocessing context for DataLoader workers: None means the platform default."""
    return None if name == "default" else multiprocessing.get_context(name)


def iterable_workers(
    end: int = 12, num_workers: int = 2, shard: bool = False, context: str = "default"
) -> dict[str, Any]:
    """Every worker gets a copy of an IterableDataset and runs its whole `__iter__`.

    Without sharding, two workers yield everything twice. The fix is inside
    the dataset: ask get_worker_info() which worker this is and how many
    there are, and yield only this worker's share.
    """
    # batch_size=None: one item at a time, so the arrival order is visible.
    loader = DataLoader(
        CountStream(0, end, shard=shard),
        batch_size=None,
        num_workers=num_workers,
        multiprocessing_context=_context(context),
    )
    items = [(int(item["value"]), int(item["worker"])) for item in loader]
    values = [value for value, _ in items]
    counts = Counter(values)
    return {
        "values in arrival order": values,
        "worker of each value": [worker for _, worker in items],
        "values delivered": len(values),
        "distinct values": len(counts),
        "values seen more than once": sorted(v for v, c in counts.items() if c > 1),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(iterable_workers())
