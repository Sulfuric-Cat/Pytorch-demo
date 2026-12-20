"""Hogwild: several processes train one model

From torch-tour core/42, Multiprocessing and futures. Runs on its own; needs torch.

Generated from src/torch_tour/core/t42_multiprocessing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
import queue as queue_errors
from collections.abc import Iterator
from typing import Any

import torch
import torch.multiprocessing as mp
from torch import nn


def _generator(seed: int) -> torch.Generator:
    # A private Generator keeps the global RNG untouched, so calling a data
    # helper never changes the random numbers of the demo that called it.
    return torch.Generator().manual_seed(seed)


def blobs(
    n: int = 300, classes: int = 3, dim: int = 2, spread: float = 0.6, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gaussian clusters with centers on a circle (in the first two dimensions)."""
    g = _generator(seed)
    per = n // classes
    angles = torch.arange(classes) * 2 * math.pi / classes
    centers = torch.zeros(classes, dim)
    centers[:, 0], centers[:, 1] = 2 * torch.cos(angles), 2 * torch.sin(angles)
    x = torch.cat(
        [centers[c] + spread * torch.randn(per, dim, generator=g) for c in range(classes)]
    )
    y = torch.arange(classes).repeat_interleave(per)
    return x, y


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


def _hogwild_worker(
    rank: int, model: nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int, lr: float, log: Any
) -> None:
    """One Hogwild trainer: ordinary SGD on its shard, writing into the shared weights."""
    # Each process would otherwise start a full thread pool; with several
    # processes that is more threads than cores and everything slows down.
    torch.set_num_threads(1)
    torch.manual_seed(rank)
    # The optimizer is created here, in the child. Its state is private to the
    # process; only the parameters themselves are shared.
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    for step in range(1, steps + 1):
        batch = torch.randint(0, x.shape[0], (32,))
        loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
        optimizer.zero_grad()
        loss.backward()
        # No lock: updates from different processes may overwrite each other.
        # Hogwild works because such collisions are rare and SGD tolerates noise.
        optimizer.step()
        log.put((rank, step, loss.item()))
    log.put((rank, None, None))  # sentinel: this worker is done


def hogwild_training(
    processes: int = 2, steps: int = 60, lr: float = 0.1, seed: int = 0
) -> Iterator[dict[str, Any]]:
    """Asynchronous SGD on CPU: every process updates the same shared weights.

    Yields one record per optimizer step of any worker, as it arrives. The
    parent never trains; its model improves because the workers write into the
    memory its parameters live in.
    """
    x, y = blobs(n=600, classes=3, seed=seed)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 3))
    # Must happen before the processes start: this is what makes the workers'
    # copies of the model point at the parent's parameters.
    model.share_memory()
    # Gradients are not shared: each process allocates its own .grad tensors.
    x.share_memory_()
    y.share_memory_()

    with torch.no_grad():
        loss_before = nn.functional.cross_entropy(model(x), y).item()
    ctx = mp.get_context("spawn")
    log = ctx.Queue()
    workers = []
    for rank in range(processes):
        # Every worker sees the whole dataset here and samples its own batches;
        # the official example gives each worker its own DataLoader instead.
        args = (rank, model, x, y, steps, lr, log)
        workers.append(ctx.Process(target=_hogwild_worker, args=args))
    for worker in workers:
        worker.start()

    try:
        running = processes
        while running:
            rank, step, loss = _receive(log, workers)
            if step is None:
                running -= 1
                continue
            yield {"process": rank, "step": step, "loss": loss}
        with torch.no_grad():
            loss_after = nn.functional.cross_entropy(model(x), y).item()
        yield {
            "process": -1,  # the parent, which only evaluated
            "step": steps,
            "loss": loss_after,
            "parent loss before": loss_before,
            "parent loss after": loss_after,
            "parameters shared": all(p.is_shared() for p in model.parameters()),
        }
    finally:
        # Also reached when the caller stops iterating early.
        _stop(workers)


if __name__ == "__main__":
    from pprint import pprint

    # The demo is a generator: it yields as it goes. Print the last result.
    *_, result = hogwild_training()
    pprint(result)
