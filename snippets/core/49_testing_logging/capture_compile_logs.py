"""torch._logging.set_logs: capture compile logs

From torch-tour core/49, Testing, monitoring and logging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t49_testing_logging.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
from collections import Counter
from collections.abc import Iterator
from typing import Any

import torch
import torch._logging
import torch.monitor


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


class _ListHandler(logging.Handler):
    """Collects log records in a list instead of printing them."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


# torch registers these loggers with propagate=False, so a handler on the root
# logger would see nothing. Artifact loggers (named like
# torch._dynamo.guards.__guards) propagate to their component's logger.
_CAPTURED_LOGGERS = (
    "torch",
    "torch._dynamo",
    "torch._functorch._aot_autograd",
    "torch._inductor",
    "torch.fx.experimental.symbolic_shapes",
)


@contextlib.contextmanager
def _torch_logs(**settings: Any) -> Iterator[_ListHandler]:
    """Apply set_logs(**settings) for one block, collect what is logged, then put
    the previous configuration back."""
    if os.environ.get("TORCH_LOGS"):
        # While TORCH_LOGS is set, set_logs() only warns and does nothing, so
        # the demo could neither change nor restore anything.
        raise Unavailable(
            "TORCH_LOGS is set in the environment, which overrides torch._logging.set_logs.",
            "Unset TORCH_LOGS to run this demo.",
        )
    # There is no public getter for the current settings, and set_logs()
    # without arguments resets to the defaults rather than to what the reader
    # had configured. The state lives in a private object; it is copied here
    # only to be able to restore it.
    from torch._logging import _internal

    saved_levels = dict(_internal.log_state.log_qname_to_level)
    saved_artifacts = set(_internal.log_state.artifact_names)
    handler = _ListHandler()
    loggers = [logging.getLogger(name) for name in _CAPTURED_LOGGERS]
    for logger in loggers:
        logger.addHandler(handler)
    try:
        # torch's own handlers write to stderr as well; that copy is discarded.
        with contextlib.redirect_stderr(io.StringIO()):
            torch._logging.set_logs(**settings)
            yield handler
    finally:
        for logger in loggers:
            logger.removeHandler(handler)
        torch._logging.set_logs()
        if saved_levels or saved_artifacts:
            _internal.log_state.log_qname_to_level.update(saved_levels)
            _internal.log_state.artifact_names.update(saved_artifacts)
            _internal._init_logs()


def _describe(record: logging.LogRecord) -> dict[str, str]:
    logger, _, artifact = record.name.partition(".__")
    first = record.getMessage().strip().splitlines()
    return {
        "logger": logger,
        # Artifact records come from a child logger whose name ends in
        # .__<artifact>; component records carry no artifact.
        "artifact": artifact,
        "level": record.levelname,
        "first line": first[0][:120] if first else "",
    }


# How TORCH_LOGS spells a component's level: +name is DEBUG, -name is ERROR.
_LEVEL_PREFIX = {"DEBUG": "+", "INFO": "", "ERROR": "-"}


def capture_compile_logs(
    dynamo_level: str = "INFO",
    artifacts: tuple[str, ...] = ("guards", "recompiles", "graph_code"),
) -> dict[str, Any]:
    """Turn on a component level and some artifacts, compile a function three
    times, and collect the records in a list through a logging handler.

    Components (dynamo, aot, inductor, ...) take a logging level; artifacts
    (guards, graph_code, recompiles, ...) are switched on with True.
    """

    def f(x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x) * 2

    level = getattr(logging, dynamo_level)
    if dynamo_level not in _LEVEL_PREFIX:
        raise ValueError(f"dynamo_level must be one of {sorted(_LEVEL_PREFIX)}")
    try:
        with _torch_logs(dynamo=level, **dict.fromkeys(artifacts, True)) as handler:
            # backend="eager" needs no C++ compiler: dynamo still traces and
            # guards, it just runs the captured graph as it is.
            compiled = torch.compile(f, backend="eager")
            compiled(torch.ones(3))
            # New dtype, then new shape: each call fails a guard and recompiles.
            compiled(torch.ones(3, dtype=torch.float64))
            compiled(torch.ones(5))
    finally:
        torch.compiler.reset()
    rows = [_describe(r) for r in handler.records]
    return {
        "records": rows,
        "per source": dict(
            Counter(f"artifact: {r['artifact']}" if r["artifact"] else r["logger"] for r in rows)
        ),
        "equivalent TORCH_LOGS": ",".join([_LEVEL_PREFIX[dynamo_level] + "dynamo", *artifacts]),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(capture_compile_logs())
