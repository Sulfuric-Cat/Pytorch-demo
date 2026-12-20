"""Sharing a TensorDict with spawned processes

From torch-tour tensordict/06, Functional calls, vmap, compile and sharing between processes. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t06_interop.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import multiprocessing
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import tensordict
import torch


def _fill_shared(shared: Any, rank: int) -> None:
    """Write into row `rank` of a TensorDict in shared memory."""
    shared["value"][rank] = float(rank + 1) * 10
    shared["pid"][rank] = os.getpid()


def _fill_memmap(prefix: str, rank: int) -> None:
    """Open a memory-mapped TensorDict by path and write into row `rank`.

    Only the path crosses the process boundary; the data stays in the files.
    """
    data = tensordict.TensorDict.load_memmap(prefix, mode="r+")
    data["value"][rank] = float(rank + 1) * 100
    data["pid"][rank] = os.getpid()


def _square_chunk(chunk: Any) -> Any:
    """What TensorDict.map runs on each chunk, in a worker process."""
    return chunk.set("y", chunk["x"] ** 2).set(
        "pid", torch.full(chunk.batch_size, os.getpid(), dtype=torch.int64)
    )


def share_between_processes(method: str = "share_memory_", workers: int = 2) -> dict[str, Any]:
    """Three ways to let worker processes write results that the parent sees, without copies.

    share_memory_() moves every leaf into shared memory; the TensorDict
    passed to a spawned process is then a handle to the same memory.
    memmap_() puts the leaves in files; a worker only needs the path.
    TensorDict.map splits the batch into chunks and runs a function on them
    in a process pool. "spawn" is used everywhere so the demo behaves the
    same on Linux, macOS and Windows; every new process imports torch and
    tensordict first, which takes seconds and dominates the time shown.
    """
    ctx = multiprocessing.get_context("spawn")
    out: dict[str, Any] = {"method": method, "parent pid": os.getpid()}
    start = time.perf_counter()
    results = tensordict.TensorDict(
        value=torch.zeros(workers),
        pid=torch.zeros(workers, dtype=torch.int64),
        batch_size=[workers],
    )
    if method == "share_memory_":
        results.share_memory_()
        out["is_shared()"] = results.is_shared()
        procs = [ctx.Process(target=_fill_shared, args=(results, r)) for r in range(workers)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
    elif method == "memmap_":
        with tempfile.TemporaryDirectory() as tmp:
            prefix = str(Path(tmp) / "results")
            results.memmap_(prefix)
            procs = [ctx.Process(target=_fill_memmap, args=(prefix, r)) for r in range(workers)]
            for p in procs:
                p.start()
            for p in procs:
                p.join()
            # Copy out of the files before the folder is deleted.
            results = results.clone()
    else:
        data = tensordict.TensorDict(x=torch.arange(8.0), batch_size=[8])
        # A private generator makes the seeds of the pool's workers reproducible.
        results = data.map(
            _square_chunk,
            num_workers=workers,
            chunksize=max(1, 8 // workers),
            mp_start_method="spawn",
            generator=torch.Generator().manual_seed(0),
        )
        out["y = x ** 2"] = results["y"].tolist()
    if "value" in results:
        out["values written by the workers"] = results["value"].tolist()
    out["pids that wrote each row"] = results["pid"].tolist()
    out["distinct worker pids"] = len(set(results["pid"].tolist()))
    out["seconds (mostly process start-up)"] = round(time.perf_counter() - start, 2)
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(share_between_processes())
