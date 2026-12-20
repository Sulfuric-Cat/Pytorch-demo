"""A child process changes the parent's tensor

From torch-tour core/42, Multiprocessing and futures. Runs on its own; needs torch.

Generated from src/torch_tour/core/t42_multiprocessing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import os
import queue as queue_errors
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


def _receive(channel: Any, processes: list[Any]) -> Any:
    """Read one item from a queue, giving up early when no worker is left to send it.

    A plain get(timeout=...) would sit out the whole timeout after a worker has
    crashed. Polling in short steps notices the dead process within a second.
    """
    waited = 0.0
    while True:
        try:
            return channel.get(timeout=0.5)
        except queue_errors.Empty:
            waited += 0.5
            alive = any(process.is_alive() for process in processes)
            if (not alive and channel.empty()) or waited > TIMEOUT:
                state = "timed out" if alive else "exited without reporting"
                raise RuntimeError(f"a worker process {state}") from None


def _increment_worker(inbox: Any, done: Any) -> None:
    """Runs in the child: change the received tensor in place, then report."""
    tensor = inbox.get(timeout=TIMEOUT)
    tensor += 1
    done.put((os.getpid(), tensor.is_shared(), tensor.sum().item()))


def shared_between_processes(n: int = 5) -> dict[str, Any]:
    """Send a tensor through a Queue and watch the child's in-place change arrive.

    Only a handle to the shared segment travels through the queue. Parent and
    child then address the same bytes: no copy on the way in, none on the way
    back, and no lock, so concurrent writers must coordinate themselves.
    """
    # The spawn context makes this run the same on Linux, macOS and Windows.
    ctx = mp.get_context("spawn")
    tensor = torch.zeros(n)
    before = tensor.is_shared()
    inbox, done = ctx.Queue(), ctx.Queue()
    process = ctx.Process(target=_increment_worker, args=(inbox, done))
    process.start()
    try:
        # Putting a tensor on a torch.multiprocessing queue moves its storage
        # to shared memory first. The tensor you hold is the shared one from
        # then on.
        inbox.put(tensor)
        child_pid, shared_in_child, child_sum = _receive(done, [process])
    finally:
        _stop([process])
    return {
        "is_shared() before put": before,
        "is_shared() after put": tensor.is_shared(),
        "parent pid": os.getpid(),
        "child pid": child_pid,
        "shared in the child": shared_in_child,
        "sum the child computed after += 1": child_sum,
        # The parent never wrote to the tensor, yet it sees the ones.
        "tensor as the parent sees it now": tensor.tolist(),
        "child exit code": process.exitcode,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(shared_between_processes())
