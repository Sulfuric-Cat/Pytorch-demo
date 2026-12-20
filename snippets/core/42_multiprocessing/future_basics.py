"""torch.futures.Future

From torch-tour core/42, Multiprocessing and futures. Runs on its own; needs torch.

Generated from src/torch_tour/core/t42_multiprocessing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import threading
from typing import Any

import torch


def future_basics(value: float = 41.0, delay: float = 0.05) -> dict[str, Any]:
    """Complete a Future by hand, chain a computation onto it, and wait for one
    that another thread completes."""
    future: torch.futures.Future = torch.futures.Future()
    seen = []
    # then() returns a new Future holding the callback's return value, so
    # steps can be chained without blocking. The callback receives the finished
    # Future and reads it with wait() or value().
    plus_one = future.then(lambda done: done.wait() + 1)
    # add_done_callback is the cheaper form for side effects: no new Future.
    future.add_done_callback(lambda done: seen.append(done.value()))
    done_before = future.done()
    future.set_result(value)

    # wait() blocks until some other thread sets the result. This is the shape
    # of every asynchronous torch API that hands out a Future (rpc_async,
    # jit-style forks): start work, keep going, wait when you need the answer.
    late: torch.futures.Future = torch.futures.Future()
    timer = threading.Timer(delay, lambda: late.set_result(torch.ones(2)))
    timer.start()
    late_value = late.wait()
    timer.join()

    failed: torch.futures.Future = torch.futures.Future()
    # A Future can also carry an error; it is raised where the value is read.
    failed.set_exception(ValueError("the computation failed"))
    try:
        failed.wait()
        error = "none"
    except ValueError as err:
        error = f"ValueError: {err}"
    return {
        "done() before set_result": done_before,
        "done() after set_result": future.done(),
        "wait()": future.wait(),
        "value()": future.value(),
        "then(lambda f: f.wait() + 1).wait()": plus_one.wait(),
        "add_done_callback saw": seen,
        "value set by another thread": late_value.tolist(),
        "wait() on a failed future raises": error,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(future_basics())
