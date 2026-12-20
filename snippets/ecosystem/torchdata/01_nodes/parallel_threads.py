"""ParallelMapper with threads: order and timing

From torch-tour torchdata/01, torchdata.nodes. Runs on its own; needs torchdata.

Generated from src/torch_tour/ecosystem/torchdata/t01_nodes.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import functools
import os
import threading
import time
from typing import Any

import torchdata.nodes as tn


def timed_work(item: int, delay: float, t0: float) -> dict[str, Any]:
    """Pretend to decode `item`, and record who did it and when.

    Every fourth item is four times slower, which makes out-of-order
    completion visible. time.time() is wall-clock time, comparable between
    processes (perf_counter is not).
    """
    start = time.time() - t0
    time.sleep(delay * (4 if item % 4 == 0 else 1))
    return {
        "item": item,
        "worker": f"pid {os.getpid()}"
        if threading.current_thread() is threading.main_thread()
        else threading.current_thread().name,
        "start": start,
        "end": time.time() - t0,
    }


def parallel_threads(
    workers: int = 4, items: int = 16, delay: float = 0.02, in_order: bool = True
) -> dict[str, Any]:
    """Threads overlap work that waits (I/O, sleeps, most torch ops release the GIL).

    in_order=True returns items in source order, holding back fast items
    until the slow one before them is done; in_order=False returns each item
    as soon as it is ready. max_concurrent (default 2 * workers) bounds the
    items in flight, and so the memory used.
    """
    t0 = time.time()
    # functools.partial binds the extra arguments: map_fn receives one item.
    node = tn.ParallelMapper(
        tn.IterableWrapper(range(items)),
        functools.partial(timed_work, delay=delay, t0=t0),
        num_workers=workers,
        in_order=in_order,
        method="thread",
    )
    events = list(tn.Loader(node))
    wall = time.time() - t0
    serial = sum(delay * (4 if i % 4 == 0 else 1) for i in range(items))
    return {
        "order received": [e["item"] for e in events],
        "threads used": len({e["worker"] for e in events}),
        "wall seconds": round(wall, 3),
        "seconds if done one by one": round(serial, 3),
        "events": events,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(parallel_threads())
