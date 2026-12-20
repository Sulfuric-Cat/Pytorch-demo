"""Allowlisting classes: add_safe_globals and safe_globals

From torch-tour core/13, Serialization and interop. Runs on its own; needs torch.

Generated from src/torch_tour/core/t13_serialization.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import enum
import io
import os
from dataclasses import dataclass
from typing import Any

import torch

SER = torch.serialization


@dataclass
class RunConfig:
    """A custom class stored in a checkpoint; weights_only=True refuses it until allowlisted."""

    lr: float = 0.1
    epochs: int = 3


class Phase(enum.Enum):
    TRAIN = "train"
    EVAL = "eval"


def _save_bytes(obj: Any) -> io.BytesIO:
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    buffer.seek(0)
    return buffer


def _error(err: Exception, limit: int = 110) -> str:
    """The first line of an error message, prefixed with its type."""
    first = str(err).strip().splitlines()[0] if str(err).strip() else ""
    return f"{type(err).__name__}: {first[:limit]}"


def _unsafe(obj: Any) -> list[str]:
    return SER.get_unsafe_globals_in_checkpoint(_save_bytes(obj))


def safe_globals_demo(lr: float = 0.05) -> dict[str, Any]:
    """Load a checkpoint that contains a custom class, without turning safety off.

    Check what the file needs with `get_unsafe_globals_in_checkpoint`, then
    allow exactly those classes, for one load (`safe_globals` context) or for
    the rest of the process (`add_safe_globals`). The demo restores the
    process-wide list at the end, so it leaves no global change behind.
    """
    checkpoint = {"weights": torch.ones(3), "config": RunConfig(lr=lr), "phase": Phase.EVAL}
    out: dict[str, Any] = {"needs": _unsafe(checkpoint)}
    try:
        torch.load(_save_bytes(checkpoint))
    except Exception as err:
        message = str(err)
        out["default load"] = _error(err, 60)
        # The error names the class and suggests the fix.
        out["error suggests add_safe_globals"] = "add_safe_globals" in message

    # Scoped: the classes are allowed inside the with block only.
    with SER.safe_globals([RunConfig, Phase]):
        loaded = torch.load(_save_bytes(checkpoint))
        inside = SER.get_safe_globals()
    out["loaded config"] = repr(loaded["config"])
    out["loaded phase"] = repr(loaded["phase"])
    # Other libraries add entries too (torch.distributed adds its DTensor
    # types), so look for ours rather than at the whole list.
    out["RunConfig in get_safe_globals(): inside / after the with block"] = (
        RunConfig in inside,
        RunConfig in SER.get_safe_globals(),
    )

    # Process-wide: keep what was there before and put it back afterwards.
    before = SER.get_safe_globals()
    try:
        SER.add_safe_globals([RunConfig, Phase])
        out["after add_safe_globals: load works"] = isinstance(
            torch.load(_save_bytes(checkpoint))["config"], RunConfig
        )
    finally:
        # clear_safe_globals removes every user-added entry; re-add the old ones.
        SER.clear_safe_globals()
        SER.add_safe_globals(before)
    # Compared as sets: the list order is not guaranteed.
    out["list restored"] = set(SER.get_safe_globals()) == set(before)

    # The trusted-file escape hatch: full pickle, can execute code from the file.
    out["weights_only=False"] = repr(
        torch.load(_save_bytes(checkpoint), weights_only=False)["config"]
    )
    # Two environment variables override the default for code you cannot edit:
    # TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 forces True everywhere, and
    # TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 makes calls that do not pass it use False.
    for name in ("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"):
        out[f"{name} in this environment"] = os.environ.get(name, "(not set)")
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(safe_globals_demo())
