"""torch.monitor.Stat: aggregate in time windows

From torch-tour core/49, Testing, monitoring and logging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t49_testing_logging.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import datetime
import gc
import time
from typing import Any

import torch
import torch._logging
import torch.monitor

_AGGREGATIONS = [
    torch.monitor.Aggregation.MEAN,
    torch.monitor.Aggregation.MIN,
    torch.monitor.Aggregation.MAX,
    torch.monitor.Aggregation.SUM,
    torch.monitor.Aggregation.COUNT,
    torch.monitor.Aggregation.VALUE,
]


def monitor_stat_windows(
    window_ms: int = 25, samples: int = 60, interval_ms: float = 2.0, seed: int = 0
) -> dict[str, Any]:
    """Add a noisy value every few milliseconds and see what each window reports.

    A Stat keeps running aggregates instead of the values, so add() is cheap
    enough for a hot loop. The window is wall-clock time; a window is logged
    by the first add() after it has expired, and the rest when the Stat is
    destroyed.
    """
    gen = torch.Generator().manual_seed(seed)
    received: list[torch.monitor.Event] = []
    handle = torch.monitor.register_event_handler(received.append)
    added = []
    try:
        start = time.perf_counter()
        created = datetime.datetime.now()
        stat = torch.monitor.Stat(
            "latency_ms", _AGGREGATIONS, datetime.timedelta(milliseconds=window_ms)
        )
        name = stat.name
        counts = []
        for i in range(samples):
            # A slow drift plus noise, like a step time that creeps up.
            value = 10 + 0.1 * i + torch.randn(1, generator=gen).item()
            stat.add(value)
            added.append({"t ms": (time.perf_counter() - start) * 1e3, "value": value})
            counts.append(stat.count)
            time.sleep(interval_ms / 1e3)
        # get() returns the aggregates of the last window that was logged
        # (zeros before the first), not of the window in progress.
        last_logged = {agg.name: v for agg, v in stat.get().items()}
        in_progress = stat.count
        # Destroying the Stat logs the partial window that is still open.
        del stat
        gc.collect()
    finally:
        torch.monitor.unregister_event_handler(handle)
    windows = []
    previous_end = 0.0
    for event in received:
        end = (event.timestamp - created).total_seconds() * 1e3
        data = {k.removeprefix(f"{name}."): v for k, v in event.data.items()}
        windows.append({"start ms": previous_end, "end ms": end, **data})
        previous_end = end
    return {
        "samples": added,
        "windows": windows,
        "event name": received[0].name if received else "",
        "keys in each event": sorted(received[0].data) if received else [],
        "stat.count after each add": counts,
        "stat.get()": last_logged,
        "values in the open window": in_progress,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(monitor_stat_windows())
