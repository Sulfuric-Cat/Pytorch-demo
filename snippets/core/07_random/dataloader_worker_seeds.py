"""DataLoader workers: one seed per worker

From torch-tour core/07, Random numbers and reproducibility. Runs on its own; needs torch.

Generated from src/torch_tour/core/t07_random.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import itertools
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info


class WorkerNoise(Dataset):
    """A dataset whose items report which worker made them and one random number.

    Defined at module level because worker processes started with the "spawn"
    method (the only one on Windows) import the dataset by name.
    """

    def __init__(self, length: int = 8) -> None:
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[int, int, int, int]:
        info = get_worker_info()  # None in the main process
        worker, worker_seed = (info.id, info.seed) if info is not None else (-1, -1)
        return index, worker, worker_seed, int(torch.randint(0, 1000, ()))


def dataloader_worker_seeds(num_workers: int = 2, seed: int = 0) -> dict[str, Any]:
    """Random numbers drawn inside DataLoader workers, for two runs with one seed.

    Each worker is a separate process with its own global stream. The loader
    draws a base seed from its `generator` and seeds worker k with base + k, so
    augmentations differ between workers yet repeat from run to run.
    """

    def run(loader_seed: int) -> list[dict[str, int]]:
        loader = DataLoader(
            WorkerNoise(),
            batch_size=2,
            num_workers=num_workers,
            # Without this the base seed comes from the global stream, and the
            # run is only reproducible if nothing else touched that stream.
            generator=torch.Generator().manual_seed(loader_seed),
        )
        rows = []
        for index, worker, worker_seed, number in loader:
            for i in range(len(index)):
                rows.append(
                    {
                        "item": int(index[i]),
                        "worker": int(worker[i]),
                        "worker seed": int(worker_seed[i]),
                        "randint drawn in worker": int(number[i]),
                    }
                )
        return rows

    first, second, other = run(seed), run(seed), run(seed + 1)
    seeds = sorted({row["worker seed"] for row in first})
    return {
        "items": first,
        "second run with the same loader seed is identical": first == second,
        "another loader seed gives other numbers": first != other,
        "worker seeds are consecutive (base + worker id)": all(
            b - a == 1 for a, b in itertools.pairwise(seeds)
        ),
        # Thread-based workers share one process, so they cannot each own the
        # global stream; thread_safe_generator() hands them a per-thread
        # generator and returns None everywhere else (as here).
        "torch.random.thread_safe_generator() in the main process": str(
            torch.random.thread_safe_generator()
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(dataloader_worker_seeds())
