"""TensorboardEventHandler

From torch-tour core/49, Testing, monitoring and logging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t49_testing_logging.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import datetime
import gc
import tempfile
import time
from typing import Any

import torch
import torch._logging
import torch.monitor


def monitor_tensorboard(writer: Any = None, samples: int = 30) -> dict[str, Any]:
    """Send Stat windows to TensorBoard as scalars.

    The handler writes only Stat events ("torch.monitor.Stat"); other events
    are ignored. Without a writer the demo uses a temporary run dir and reads
    the scalars back.
    """
    from torch.utils.tensorboard import SummaryWriter

    with contextlib.ExitStack() as stack:
        if writer is None:
            folder = stack.enter_context(tempfile.TemporaryDirectory())
            writer = SummaryWriter(log_dir=folder)
            stack.callback(writer.close)
        handle = torch.monitor.register_event_handler(torch.monitor.TensorboardEventHandler(writer))
        try:
            stat = torch.monitor.Stat(
                "step_time_ms",
                [torch.monitor.Aggregation.MEAN, torch.monitor.Aggregation.MAX],
                datetime.timedelta(milliseconds=10),
            )
            for i in range(samples):
                stat.add(5.0 + (i % 7))
                time.sleep(0.001)
            del stat
            gc.collect()
            torch.monitor.log_event(
                torch.monitor.Event("not.a.stat", datetime.datetime.now(), {"x": 1.0})
            )
        finally:
            torch.monitor.unregister_event_handler(handle)
        writer.flush()
        scalars = _read_scalars(writer.log_dir)
    return {
        "tags": sorted(scalars),
        "points per tag": {tag: len(points) for tag, points in scalars.items()},
        # The handler passes a walltime but no step, so every point lands on
        # step 0; TensorBoard's "relative" or "wall" x-axis shows them apart.
        "steps used": sorted({step for points in scalars.values() for step, _ in points}),
        "step_time_ms.mean": [v for _, v in scalars.get("step_time_ms.mean", [])],
    }


def _read_scalars(log_dir: str) -> dict[str, list[tuple[int, float]]]:
    """Read every scalar of a TensorBoard run back, as {tag: [(step, value)]}."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    accumulator = EventAccumulator(str(log_dir))
    accumulator.Reload()
    return {
        tag: [(s.step, s.value) for s in accumulator.Scalars(tag)]
        for tag in accumulator.Tags()["scalars"]
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(monitor_tensorboard())
