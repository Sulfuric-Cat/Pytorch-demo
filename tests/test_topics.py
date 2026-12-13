"""Smoke test: call every demo of every topic with its fast arguments on CPU.

Demos that cannot run on this machine are skipped, and the skip message is the
same reason the GUI shows, so `pytest -ra` doubles as a report of what this
machine lacks.
"""

from __future__ import annotations

import inspect

import pytest

from torch_tour import registry
from torch_tour.env import Unavailable, missing

# Demos marked slow=True (training runs, compilation, process launches) get more time.
SLOW_TIMEOUT = 600

CASES = [
    pytest.param(
        entry,
        fn,
        id=f"{entry.topic.id}::{fn.__name__}",
        marks=[pytest.mark.timeout(SLOW_TIMEOUT)] if fn.__demo__.slow else [],
    )
    for entry in registry.all_topics()
    for fn in entry.demos()
]


@pytest.mark.parametrize(("entry", "fn"), CASES)
def test_demo_runs(entry, fn):
    info = fn.__demo__
    gap = missing(*entry.topic.requires, *info.requires)
    if gap is not None:
        pytest.skip(f"{gap.reason} {gap.fix}".strip())
    try:
        result = fn(**info.fast)
        if inspect.isgenerator(result):
            # Training demos yield one record per step; run them to the end.
            result = list(result)
            assert result, "a streaming demo must yield at least one record"
    except Unavailable as err:
        pytest.skip(str(err))
    assert result is not None, "a demo must return data for the GUI to render"


def test_there_are_demos():
    assert CASES, "no demos were discovered"
