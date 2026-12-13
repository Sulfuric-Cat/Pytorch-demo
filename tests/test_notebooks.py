"""Run every notebook headless.

marimo notebooks are plain Python modules with an `app` object, and `app.run()`
executes the cell graph without a browser. Cells behind a run button stop early
(the button is unpressed), so this exercises everything a reader sees on load.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from torch_tour import registry

pytest.importorskip(
    "marimo", reason="the gui dependency group is not installed (uv sync --group gui)"
)

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").rglob("*.py"))


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"notebook_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.notebook
@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: str(p.relative_to(ROOT / "notebooks")))
def test_notebook_runs(path, monkeypatch):
    monkeypatch.chdir(ROOT)  # the home notebook reads docs/coverage.md
    outputs, _defs = _load(path).app.run()
    assert outputs, "the notebook produced no output"


def test_every_topic_has_a_notebook_and_every_notebook_a_topic():
    expected = {entry.notebook for entry in registry.all_topics()} | {"home.py"}
    actual = {p.relative_to(ROOT / "notebooks").as_posix() for p in NOTEBOOKS}
    assert actual == expected
