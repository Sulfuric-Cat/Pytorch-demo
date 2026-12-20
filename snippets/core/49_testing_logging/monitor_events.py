"""torch.monitor: events and handlers

From torch-tour core/49, Testing, monitoring and logging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t49_testing_logging.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import datetime
from typing import Any

import torch
import torch._logging
import torch.monitor


def monitor_events(epochs: int = 3) -> dict[str, Any]:
    """Log structured events and receive them in a handler.

    log_event does nothing by itself: it calls every registered handler, in
    the calling thread. A handler is where events go to a file, a dashboard or
    a metrics service.
    """
    received: list[torch.monitor.Event] = []
    handle = torch.monitor.register_event_handler(received.append)
    try:
        start = datetime.datetime.now()
        for epoch in range(epochs):
            # data values must be data_value_t: str, float, int or bool.
            event = torch.monitor.Event(
                name="train.epoch",
                timestamp=start + datetime.timedelta(seconds=epoch),
                data={"epoch": epoch, "loss": 1.0 / (epoch + 1), "phase": "train", "best": True},
            )
            torch.monitor.log_event(event)
    finally:
        # Handlers are process-wide; an unregistered handler never leaks into
        # the next demo.
        torch.monitor.unregister_event_handler(handle)
    after = len(received)
    torch.monitor.log_event(
        torch.monitor.Event(name="ignored", timestamp=datetime.datetime.now(), data={})
    )
    return {
        # The handle is the only way to unregister; it cannot be built by hand.
        "handle is an EventHandlerHandle": isinstance(handle, torch.monitor.EventHandlerHandle),
        "events received": [
            {"name": e.name, "seconds": (e.timestamp - start).total_seconds(), **e.data}
            for e in received
        ],
        "data types after the round trip": {
            k: type(v).__name__ for k, v in received[0].data.items()
        },
        "received after unregister": len(received) - after,
        "data_value_t": torch.monitor.data_value_t.__doc__.strip(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(monitor_events())
