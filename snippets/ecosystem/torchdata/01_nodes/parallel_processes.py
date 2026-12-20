"""ParallelMapper with processes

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


def _stop_process_workers(node: Any) -> None:
    """Shut down a process-mode ParallelMapper's workers now.

    torchdata 0.11 has no public shutdown: its iterator stops the workers only
    in a finalizer, which joins them with a short timeout but never terminates
    one that is still waiting. A pipeline kept alive (say, by a notebook cell)
    therefore keeps its worker processes, and they can outlive the notebook.
    This reaches the iterator through private attributes, so it is guarded.
    """
    inner = getattr(getattr(node, "_it", None), "_it", None)
    if inner is None or not hasattr(inner, "_shutdown"):
        return
    inner._shutdown()
    for worker in getattr(inner, "_workers", []):
        # Thread workers have no terminate(); process workers may still be alive.
        if hasattr(worker, "terminate") and worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)


def parallel_processes(workers: int = 2, items: int = 8, delay: float = 0.05) -> dict[str, Any]:
    """Processes sidestep the GIL for pure-Python work, at the price of start-up and pickling.

    Each worker is a new Python process ("spawn" here, the only choice on
    Windows): it imports torch and this module first, which takes seconds,
    and every item and result is pickled across. Use processes for
    CPU-bound Python code; threads for everything that releases the GIL.
    """
    t0 = time.time()
    node = tn.ParallelMapper(
        tn.IterableWrapper(range(items)),
        functools.partial(timed_work, delay=delay, t0=t0),
        num_workers=workers,
        method="process",
        # Explicit "spawn": the same behaviour on every OS (fork is Linux only).
        multiprocessing_context="spawn",
    )
    try:
        events = list(tn.Loader(node))
    finally:
        _stop_process_workers(node)
    return {
        "order received": [e["item"] for e in events],
        "processes used": len({e["worker"] for e in events}),
        "parent pid": os.getpid(),
        "wall seconds (start-up included)": round(time.time() - t0, 2),
        "first item started after (s)": round(min(e["start"] for e in events), 2),
        "events": events,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(parallel_processes())
