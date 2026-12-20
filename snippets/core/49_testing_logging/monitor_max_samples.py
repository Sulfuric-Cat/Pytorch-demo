"""Stat with max_samples

From torch-tour core/49, Testing, monitoring and logging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t49_testing_logging.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import datetime
import gc
from typing import Any

import torch
import torch._logging
import torch.monitor


def monitor_max_samples(max_samples: int = 3, adds: int = 8) -> dict[str, Any]:
    """Cap how many values one window takes, so windows stay comparable."""
    received: list[torch.monitor.Event] = []
    handle = torch.monitor.register_event_handler(received.append)
    try:
        # A long window: nothing would be logged by time during this demo.
        stat = torch.monitor.Stat(
            "capped",
            [torch.monitor.Aggregation.COUNT, torch.monitor.Aggregation.SUM],
            datetime.timedelta(seconds=60),
            max_samples=max_samples,
        )
        trace = []
        for value in range(adds):
            stat.add(value)
            trace.append({"add": value, "count": stat.count, "events so far": len(received)})
        del stat
        gc.collect()
    finally:
        torch.monitor.unregister_event_handler(handle)
    return {
        "trace": trace,
        # Reaching max_samples logs the window right away; later adds in the
        # same window are dropped.
        "logged": [dict(e.data) for e in received],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(monitor_max_samples())
