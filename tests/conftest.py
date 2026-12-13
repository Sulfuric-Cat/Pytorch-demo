"""Shared test setup: keep tests headless, quiet and independent of each other."""

from __future__ import annotations

import os

import pytest
import torch

# Must be set before matplotlib is first imported anywhere.
os.environ.setdefault("MPLBACKEND", "Agg")


@pytest.fixture(autouse=True)
def _isolate_torch_state(tmp_path, monkeypatch):
    """Demos may touch process-wide torch settings. Each is supposed to restore
    them; this fixture makes one demo's mistake fail that demo's test instead of
    corrupting the tests that run after it."""
    monkeypatch.setenv("TORCH_TOUR_RUNS", str(tmp_path / "runs"))
    dtype = torch.get_default_dtype()
    threads = torch.get_num_threads()
    torch.manual_seed(0)
    yield
    leaked = []
    if torch.get_default_dtype() != dtype:
        leaked.append(f"default dtype left at {torch.get_default_dtype()}")
        torch.set_default_dtype(dtype)
    if torch.get_num_threads() != threads:
        leaked.append(f"thread count left at {torch.get_num_threads()}")
        torch.set_num_threads(threads)
    if torch.tensor(1.0).device.type != "cpu":
        leaked.append("default device left on an accelerator")
        torch.set_default_device("cpu")
    if leaked:
        pytest.fail("global torch state leaked: " + "; ".join(leaked))
