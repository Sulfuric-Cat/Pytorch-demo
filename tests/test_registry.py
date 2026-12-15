"""The registry is what the GUI, the tests and the coverage check rely on."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

from torch_tour import registry

ROOT = Path(__file__).resolve().parents[1]
ENTRIES = registry.all_topics()


def test_topic_ids_are_unique_and_ordered():
    ids = [e.topic.id for e in ENTRIES]
    assert len(ids) == len(set(ids))
    core = [i for i in ids if i.startswith("core/")]
    assert core == sorted(core)


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda e: e.topic.id)
def test_topic_is_complete(entry):
    topic, module = entry.topic, entry.module
    stem = entry.module_name.rsplit(".", 1)[1]
    assert int(stem[1:3]) == topic.number, "module number and topic id disagree"
    group_package = entry.module_name.split(".")[-2]
    assert group_package == topic.group, "module package and topic id disagree"

    assert topic.apis, "a topic must list the APIs it demonstrates"
    assert len({a.name for a in topic.apis}) == len(topic.apis), "duplicate API entries"
    assert module.__doc__ and "Docs:" in module.__doc__, "module docstring must link to the docs"
    assert entry.demos(), "a topic needs at least one demo"
    assert (ROOT / "notebooks" / entry.notebook).is_file(), f"missing notebook {entry.notebook}"


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda e: e.topic.id)
def test_listed_apis_appear_in_the_code(entry):
    """Every API a topic claims to demonstrate must be used in its demos."""
    # Demos, helper functions and helper classes (a custom Tracer, Joinable or
    # pruning method is how some APIs are demonstrated). Same rule as
    # tools/check_topic.py, so the two never disagree.
    code = "\n".join(
        inspect.getsource(obj)
        for obj in vars(entry.module).values()
        if (inspect.isfunction(obj) or inspect.isclass(obj)) and obj.__module__ == entry.module_name
    )
    unused = [
        api.name
        for api in entry.topic.apis
        if not re.search(rf"\b{re.escape(api.name.split('.')[-1])}\b", code)
    ]
    assert not unused, f"listed but not demonstrated: {unused}"


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda e: e.topic.id)
def test_demos_explain_themselves(entry):
    for fn in entry.demos():
        assert fn.__doc__, f"{fn.__name__} needs a docstring"
        assert "#" in registry.source(fn), f"{fn.__name__} has no comments explaining why"
        assert "@demo" not in registry.source(fn)


def test_topic_modules_do_not_import_marimo():
    """Logic stays GUI-independent: only torch_tour.gui may import marimo."""
    offenders = []
    for path in (ROOT / "src" / "torch_tour").rglob("*.py"):
        if "gui" in path.parts:
            continue
        if re.search(r"^\s*(import|from)\s+marimo\b", path.read_text(encoding="utf-8"), re.M):
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, offenders
