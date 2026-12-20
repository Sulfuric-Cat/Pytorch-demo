"""The standalone copies of the demos in snippets/ are current and run on their own.

tools/snippets.py generates one script per demo. These tests check that the
committed files match what the generator writes now, and run every snippet
in a separate process where torch_tour cannot be imported, with the same fast
arguments as tests/test_topics.py.
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from torch_tour import registry
from torch_tour.env import missing

ROOT = Path(__file__).resolve().parents[1]


def test_snippets_are_up_to_date():
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "snippets.py"), "--check"],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("entry", registry.all_topics(), ids=lambda entry: entry.topic.id)
def test_snippets_run_without_torch_tour(entry, tmp_path):
    folder = registry.SNIPPETS / entry.notebook.removesuffix(".py")
    jobs = []
    for fn in entry.demos():
        info = fn.__demo__
        gap = missing(*entry.topic.requires, *info.requires)
        if gap is not None:
            continue  # test_topics reports the reason
        jobs.append((registry.snippet_stem(fn.__name__), fn.__name__, info.fast))
    if not jobs:
        pytest.skip(f"no demo of {entry.topic.id} can run here")
    spec = tmp_path / "jobs.pickle"
    spec.write_bytes(pickle.dumps((str(folder), jobs)))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "run_snippets.py"), str(spec)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=1700,
        cwd=tmp_path,
        env=env,
    )
    results = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
    failed = [r for r in results if r["status"] == "fail"]
    report = "\n".join(f"--- {r['file']} ---\n{r['detail']}" for r in failed)
    assert done.returncode == 0, done.stderr[-3000:]
    assert len(results) == len(jobs), f"runner stopped early:\n{done.stderr[-3000:]}"
    assert not failed, report
