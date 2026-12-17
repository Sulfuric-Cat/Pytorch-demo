"""Shared test setup: keep tests headless, quiet and independent of each other."""

from __future__ import annotations

import os
import sys

import pytest
import torch
from torch.distributions import Distribution

from torch_tour.env import Unavailable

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
    # Private, but torch has no public getter; importing torchrl changes it.
    validate = Distribution._validate_args
    torchrl_loaded = "torchrl.modules" in sys.modules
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
    # Importing torchrl for the first time switches validation off on purpose
    # (its distributions need that), so a change from that import is not a leak.
    first_torchrl_import = not torchrl_loaded and "torchrl.modules" in sys.modules
    if Distribution._validate_args != validate and not first_torchrl_import:
        leaked.append(f"distribution validation default left at {Distribution._validate_args}")
        Distribution.set_default_validate_args(validate)
    if leaked:
        pytest.fail("global torch state leaked: " + "; ".join(leaked))


def pytest_runtest_logreport(report):
    """In CI, print each failure as soon as it happens. pytest prints tracebacks
    only at the end, so a test that kills the whole process (a crashed worker on
    Windows, say) would otherwise hide every failure before it."""
    if os.environ.get("CI") and report.failed:
        print(f"\n--- FAILED {report.nodeid} ({report.when}) ---", file=sys.stderr)
        print(report.longreprtext, file=sys.stderr, flush=True)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """A demo that raises Unavailable (a missing library, a build without a
    feature) skips the test with its reason, as the GUI shows the reason
    instead of failing. Tests that expect Unavailable catch it themselves."""
    try:
        return (yield)
    except Unavailable as err:
        pytest.skip(f"unavailable here: {err}")
