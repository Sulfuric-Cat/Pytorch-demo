"""Seeing inside with torch._logging.set_logs

From torch-tour core/32, torch.compile. Runs on its own; needs torch.

Generated from src/torch_tour/core/t32_compile.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import warnings
from typing import Any

import torch
import torch._dynamo
import torch._inductor


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


# Every torch log line starts with a level letter, a timestamp, the process id and
# the emitting file. Stripping that prefix leaves the part worth reading.
_LOG_PREFIX = re.compile(r"^[VIWE]\d{4} [\d:.]+ \d+ \S+\] (\[\d+/\d+(_\d+)?\] )?(\[\w+\] ?)?")


def _clean_log(text: str, limit: int = 60) -> str:
    lines = [_LOG_PREFIX.sub("", line) for line in text.splitlines()]
    if len(lines) > limit:
        lines = [*lines[:limit], f"... ({len(lines) - limit} more lines)"]
    return "\n".join(lines)


def compile_logs(artifact: str = "graph_code") -> dict[str, Any]:
    """Capture one logging artifact while a function compiles twice.

    `artifact` is one of "graph_code", "guards", "recompiles", "graph_breaks",
    "bytecode", "aot_graphs".
    """
    if os.environ.get("TORCH_LOGS"):
        # set_logs() is ignored while the environment variable is set, so the
        # demo could neither enable its artifact nor restore the reader's choice.
        raise Unavailable(
            "TORCH_LOGS is set in the environment, which overrides torch._logging.set_logs.",
            "Unset TORCH_LOGS to run this demo.",
        )

    def f(x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] > 3:
            os.getpid()  # causes a graph break on the second call
        return torch.sin(x) + x.cos()

    captured = io.StringIO()
    try:
        # torch loggers write to sys.stderr; redirecting it collects the text
        # without touching logging handlers. Python warnings go to stderr too,
        # so they are silenced to keep the capture to the log artifact.
        with contextlib.redirect_stderr(captured), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch._logging.set_logs(**{artifact: True})
            # aot_graphs only exist when AOTAutograd runs, hence aot_eager.
            compiled = torch.compile(f, backend="aot_eager")
            compiled(torch.ones(3))
            compiled(torch.ones(4))
    finally:
        # Calling set_logs() with no arguments restores the defaults.
        torch._logging.set_logs()
        torch.compiler.reset()
    text = captured.getvalue()
    return {
        "artifact": artifact,
        "equivalent environment variable": f"TORCH_LOGS={artifact}",
        "lines": len(text.splitlines()),
        "log": _clean_log(text),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(compile_logs())
