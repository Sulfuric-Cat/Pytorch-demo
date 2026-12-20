"""torch.multiprocessing.spawn and start_processes

From torch-tour core/42, Multiprocessing and futures. Runs on its own; needs torch.

Generated from src/torch_tour/core/t42_multiprocessing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.multiprocessing as mp

# How long the parent waits for a worker before giving up. Spawned workers have
# to import torch first, which takes seconds on a busy machine.
TIMEOUT = 120.0


def _stop(processes: list[Any]) -> None:
    """Join workers with a timeout and terminate any that are still alive, so a
    stuck child can never outlive (or hang) the demo that started it."""
    for process in processes:
        process.join(timeout=10)
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)


def _fill_worker(index: int, result: torch.Tensor, fail_in: int) -> None:
    """Entry point for spawn(): called as fn(process_index, *args)."""
    if index == fail_in:
        raise ValueError(f"worker {index} was asked to fail")
    # Intra-op threads multiply with processes; one each avoids oversubscription.
    torch.set_num_threads(1)
    result[index] = (index + 1) * 10


def spawn_and_join(nprocs: int = 2, show_error: bool = True) -> dict[str, Any]:
    """Start several workers with one call, join them, and see how errors travel.

    spawn() adds what a hand-written loop over Process objects lacks: if one
    worker dies, the others are terminated and the parent gets an exception
    carrying the child's traceback.
    """
    result = torch.zeros(nprocs).share_memory_()
    # join=True blocks until every worker has finished. Each worker receives its
    # index as the first argument.
    mp.spawn(_fill_worker, args=(result, -1), nprocs=nprocs, join=True)
    out: dict[str, Any] = {"filled by spawn(join=True)": result.tolist()}

    result.zero_()
    # start_processes is the same with a choice of start method. join=False
    # returns a context whose join(timeout) reports True once all workers are
    # done, so the parent can do other work in between.
    context = mp.start_processes(
        _fill_worker, args=(result, -1), nprocs=nprocs, join=False, start_method="spawn"
    )
    # The docs page lists this class under its old name, SpawnContext; since
    # torch 1.4 the object returned is a ProcessContext.
    out["context type"] = type(context).__name__
    out["is a ProcessContext"] = isinstance(context, mp.ProcessContext)
    out["worker pids are distinct from the parent"] = os.getpid() not in context.pids()
    try:
        waited = 0.0
        while not context.join(timeout=1.0):
            waited += 1.0
            if waited > TIMEOUT:
                raise RuntimeError("workers did not finish in time")
    finally:
        _stop(context.processes)
    out["filled by start_processes(join=False)"] = result.tolist()

    if show_error:
        try:
            mp.spawn(_fill_worker, args=(result, 0), nprocs=nprocs, join=True)
            out["error from a failing worker"] = "none"
        except mp.ProcessRaisedException as err:
            # The child's traceback is part of the message.
            lines = str(err).strip().splitlines()
            out["error from a failing worker"] = f"{type(err).__name__}: {lines[-1]}"
            out["the message includes the child traceback"] = "Traceback" in str(err)
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(spawn_and_join())
