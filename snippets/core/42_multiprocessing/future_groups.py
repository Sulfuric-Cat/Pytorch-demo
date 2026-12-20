"""collect_all and wait_all

From torch-tour core/42, Multiprocessing and futures. Runs on its own; needs torch.

Generated from src/torch_tour/core/t42_multiprocessing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import sys
from typing import Any

import torch


def _wait_all_with_a_failure() -> str:
    """wait_all over a finished future and a failed one: the error is raised."""
    ok: torch.futures.Future = torch.futures.Future()
    ok.set_result(0)
    broken: torch.futures.Future = torch.futures.Future()
    broken.set_exception(RuntimeError("one of them failed"))
    try:
        torch.futures.wait_all([ok, broken])
    except RuntimeError as err:
        return f"RuntimeError: {err}"
    return "none"


def future_groups(count: int = 3) -> dict[str, Any]:
    """Combine several futures into one, or wait for all of them at once."""
    futures = [torch.futures.Future() for _ in range(count)]
    # collect_all does not block: it returns a Future that completes when the
    # last input does, so "all of them" can itself be chained with then().
    combined = torch.futures.collect_all(futures)
    total = combined.then(lambda done: sum(f.wait() for f in done.wait()))
    progress = []
    for i, future in enumerate(futures):
        future.set_result(i * 10)
        progress.append(combined.done())

    # wait_all blocks and returns the values. If any input failed, it raises
    # that error.
    values = torch.futures.wait_all(futures)
    if sys.platform == "win32":
        # On native Windows, torch 2.15 ends the whole Python process here,
        # without an exception (seen on GitHub's Windows runners; the test
        # suite checks it in a subprocess). So this step only runs elsewhere.
        error = "skipped on Windows: wait_all with a failed future ends the process"
    else:
        error = _wait_all_with_a_failure()
    return {
        "combined.done() after each set_result": progress,
        # The combined future holds the futures themselves, not their values.
        "collect_all(...).wait() returns": type(combined.wait()[0]).__name__,
        "sum chained with then()": total.wait(),
        "wait_all(futures)": values,
        "wait_all with a failed future": error,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(future_groups())
