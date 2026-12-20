"""TORCH_LOGS syntax and what it sets

From torch-tour core/49, Testing, monitoring and logging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t49_testing_logging.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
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


def _torch_logs_to_settings(setting: str) -> dict[str, Any]:
    """Translate a TORCH_LOGS string into set_logs keyword arguments, following
    the documented rules: "+name" is DEBUG, "name" INFO, "-name" ERROR for a
    component; an artifact name means True (a prefix is ignored)."""
    artifacts = {
        "guards",
        "recompiles",
        "graph_code",
        "graph",
        "graph_breaks",
        "bytecode",
        "aot_graphs",
        "output_code",
    }
    settings: dict[str, Any] = {}
    for item in filter(None, (part.strip() for part in setting.split(","))):
        name = item.lstrip("+-")
        if name in artifacts:
            settings[name] = True
        else:
            prefix = item[0] if item[0] in "+-" else ""
            settings[name] = {"+": logging.DEBUG, "": logging.INFO, "-": logging.ERROR}[prefix]
    return settings


def torch_logs_syntax(setting: str = "+dynamo,aot,guards") -> dict[str, Any]:
    """The environment variable and set_logs say the same thing in two notations.

    TORCH_LOGS is read when torch is imported and wins over set_logs, so it is
    the tool for scripts you do not want to edit; set_logs is for code.
    """
    settings = _torch_logs_to_settings(setting)
    # One logger per component is enough to see the effect: the component's
    # other loggers get the same level.
    probes = {
        "dynamo": "torch._dynamo",
        "aot": "torch._functorch._aot_autograd",
        "inductor": "torch._inductor",
    }
    # getEffectiveLevel, not .level: torch sets the component's top logger
    # and leaves the loggers below it at NOTSET, so they inherit.
    with _torch_logs(**settings):
        levels = {
            component: logging.getLevelName(logging.getLogger(name).getEffectiveLevel())
            for component, name in probes.items()
        }
    after = {
        component: logging.getLevelName(logging.getLogger(name).getEffectiveLevel())
        for component, name in probes.items()
    }
    return {
        "TORCH_LOGS": setting,
        "set_logs(...)": ", ".join(
            f"{k}={v}" if isinstance(v, bool) else f"{k}=logging.{logging.getLevelName(v)}"
            for k, v in settings.items()
        ),
        "effective levels while set": levels,
        "effective levels after restoring": after,
        "rules": [
            "+component: DEBUG (more output)",
            "component: INFO",
            "-component: ERROR (less output)",
            "artifact: on (a + or - prefix makes no difference)",
            "all: every component at once, e.g. TORCH_LOGS=+all",
            "a module name (e.g. my.module) works too and sets that logger",
        ],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(torch_logs_syntax())
