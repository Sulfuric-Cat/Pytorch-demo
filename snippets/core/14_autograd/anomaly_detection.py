"""Anomaly detection finds the operation behind a NaN

From torch-tour core/14, Autograd mechanics and the graph. Runs on its own; needs torch.

Generated from src/torch_tour/core/t14_autograd.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import torch


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def anomaly_detection(check_nan: bool = True) -> dict[str, Any]:
    """A finite loss with a NaN gradient, and how detect_anomaly locates it.

    `where(x > 0, sqrt(x), 0)` is finite at x = 0, but backward still evaluates
    sqrt's derivative there: 0 · inf = NaN. Anomaly mode checks every backward
    function's output and records where each forward operation was called.
    """
    x = torch.tensor([0.0, 4.0], requires_grad=True)

    def loss_fn() -> torch.Tensor:
        return torch.where(x > 0, torch.sqrt(x), 0.0).sum()

    loss = loss_fn()
    silent = torch.autograd.grad(loss, x)[0]

    was_enabled = torch.is_anomaly_enabled()
    was_checking = torch.is_anomaly_check_nan_enabled()
    with warnings.catch_warnings(record=True) as caught:
        # Anomaly mode reports the forward traceback as a warning; record it
        # instead of letting it scroll past in a terminal.
        warnings.simplefilter("always")
        with torch.autograd.detect_anomaly(check_nan=check_nan):
            inside = torch.is_anomaly_enabled()
            message = _error(lambda: loss_fn().backward())
    traceback = next((str(w.message) for w in caught if "Traceback" in str(w.message)), "")

    try:
        # The same switch as a function, e.g. driven by a --debug flag.
        torch.autograd.set_detect_anomaly(True, check_nan=False)
        as_function = (torch.is_anomaly_enabled(), torch.is_anomaly_check_nan_enabled())
    finally:
        # Anomaly mode slows every operation down; never leave it switched on.
        torch.autograd.set_detect_anomaly(was_enabled, check_nan=was_checking)

    # The fix: make the masked branch safe before it is evaluated.
    safe = torch.where(x > 0, torch.sqrt(torch.where(x > 0, x, 1.0)), 0.0).sum()
    return {
        "loss": loss.item(),
        "gradient without anomaly mode": silent,
        "is_anomaly_enabled() inside detect_anomaly": inside,
        f"backward under detect_anomaly(check_nan={check_nan})": message,
        "forward traceback reported": traceback.splitlines()[0] if traceback else "none",
        "traceback names this demo": "loss_fn" in traceback,
        "(enabled, check_nan) after set_detect_anomaly(True, check_nan=False)": as_function,
        "is_anomaly_enabled() afterwards": torch.is_anomaly_enabled(),
        "gradient of the fixed expression": torch.autograd.grad(safe, x)[0],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(anomaly_detection())
