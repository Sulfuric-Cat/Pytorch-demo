"""torch.multiprocessing.spawn: the other way to start the ranks

From torch-tour core/44, DistributedDataParallel. Runs on its own; needs torch.

Generated from src/torch_tour/core/t44_ddp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import json
import tempfile
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

_TIMEOUT = 120.0


def spawn_worker(index: int, world_size: int, folder: str) -> None:
    """Target for torch.multiprocessing.spawn: the process index comes first."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(Path(folder) / "rendezvous").as_uri(),
        rank=index,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    x = torch.ones(1) * (index + 1)
    dist.all_reduce(x)
    # spawn does not return values; a file (or a queue) carries them back.
    (Path(folder) / f"rank{index}.json").write_text(json.dumps({"rank": index, "sum": x.item()}))
    dist.destroy_process_group()


def spawn_utility(nprocs: int = 2) -> list[dict[str, Any]]:
    """Start the ranks from Python with `torch.multiprocessing.spawn` instead of torchrun."""
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as tmp:
        # join=False returns a context right away, so the wait can have a deadline;
        # join=True would block for as long as a stuck worker lives.
        context = mp.spawn(
            spawn_worker, args=(nprocs, tmp), nprocs=nprocs, join=False, start_method="spawn"
        )
        deadline = time.monotonic() + _TIMEOUT
        try:
            # join() returns True once all processes have exited, and raises with
            # the worker's traceback if one of them failed.
            while not context.join(timeout=1.0):
                if time.monotonic() > deadline:
                    raise RuntimeError(f"workers did not finish within {_TIMEOUT:.0f} s")
        finally:
            for process in context.processes:
                if process.is_alive():
                    process.terminate()
                    process.join(5.0)
        files = sorted(Path(tmp).glob("rank*.json"))
        return [json.loads(file.read_text()) for file in files]


if __name__ == "__main__":
    from pprint import pprint

    pprint(spawn_utility())
