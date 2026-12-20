"""Topic and demo metadata, plus discovery of every topic module.

Why a registry: the home notebook, the test suite and the coverage check all need
the same list of topics and demos. Deriving that list from the modules themselves
means a topic cannot exist without being tested and listed.

A topic module looks like this::

    TOPIC = Topic(id="core/01", title="...", summary="...", apis=(Api("torch.arange"), ...))

    @demo("Creation ops")
    def creation_gallery(n: int = 5) -> dict[str, torch.Tensor]:
        ...

Demos are plain functions that return data. Nothing in here imports marimo.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import pkgutil
import re
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import cache
from importlib import resources
from pathlib import Path
from types import ModuleType
from typing import Any

STABILITIES = ("stable", "beta", "prototype", "alpha", "experimental", "maintenance")

# Topic modules are named tNN_<name>.py so that they sort in study order and
# are still valid Python identifiers (a module name cannot start with a digit).
_TOPIC_MODULE = re.compile(r"^t(\d\d)_\w+$")
_TOPIC_ID = re.compile(r"^[a-z]+/\d\d$")


@dataclass(frozen=True)
class Api:
    """One public API a topic demonstrates.

    `name` is the fully qualified name as the docs spell it, e.g. "torch.arange".
    `stability` is the label the official docs give it (see docs/coverage.md).
    """

    name: str
    stability: str = "stable"
    url: str | None = None  # filled from doc_links.json when left empty

    def __post_init__(self) -> None:
        if self.stability not in STABILITIES:
            raise ValueError(f"{self.name}: unknown stability {self.stability!r}")

    @property
    def link(self) -> str:
        """Best documentation link we know for this API."""
        return self.url or doc_links().get(self.name) or _search_url(self.name)


@dataclass(frozen=True)
class Topic:
    """Metadata of one topic module."""

    id: str  # "core/01" or "torchvision/03"
    title: str
    summary: str
    apis: tuple[Api, ...]
    # Capabilities (see env.py) the whole topic needs. Individual demos can
    # require more; a topic-level requirement skips every demo at once.
    requires: tuple[str, ...] = ()
    docs: tuple[str, ...] = ()  # extra reading: user guides, tutorials

    def __post_init__(self) -> None:
        if not _TOPIC_ID.match(self.id):
            raise ValueError(f"topic id {self.id!r} must look like 'core/01'")

    @property
    def group(self) -> str:
        return self.id.split("/")[0]

    @property
    def number(self) -> int:
        return int(self.id.split("/")[1])


@dataclass(frozen=True)
class DemoInfo:
    """What the @demo decorator records about a function."""

    title: str
    # Demos slower than about a second are gated behind a run button in the GUI.
    slow: bool = False
    requires: tuple[str, ...] = ()
    # Arguments that make the demo finish quickly; used by the smoke tests.
    fast: dict[str, Any] = field(default_factory=dict)
    # True for training demos, which are generators yielding one record per step.
    streaming: bool = False


def demo(
    title: str,
    *,
    slow: bool = False,
    requires: tuple[str, ...] = (),
    fast: dict[str, Any] | None = None,
) -> Callable[[Callable], Callable]:
    """Mark a function as a demo. The function itself is returned unchanged,
    so `inspect.getsource` still shows exactly what the reader should study."""

    def mark(fn: Callable) -> Callable:
        fn.__demo__ = DemoInfo(  # type: ignore[attr-defined]
            title=title,
            slow=slow,
            requires=tuple(requires),
            fast=dict(fast or {}),
            streaming=inspect.isgeneratorfunction(fn),
        )
        return fn

    return mark


def demos(module: ModuleType) -> list[Callable]:
    """Demo functions defined in `module`, in source order."""
    found = [
        obj
        for obj in vars(module).values()
        if callable(obj)
        and hasattr(obj, "__demo__")
        and getattr(obj, "__module__", None) == module.__name__
    ]
    return sorted(found, key=lambda fn: inspect.getsourcelines(fn)[1])


def source(fn: Callable) -> str:
    """Source of a demo without the decorator line, for display next to its output."""
    lines = inspect.getsource(fn).splitlines()
    start = next(i for i, line in enumerate(lines) if line.lstrip().startswith("def "))
    return "\n".join(lines[start:])


@dataclass(frozen=True)
class TopicEntry:
    """A discovered topic: its metadata, its module and where its notebook lives."""

    topic: Topic
    module_name: str

    @property
    def module(self) -> ModuleType:
        return importlib.import_module(self.module_name)

    @property
    def notebook(self) -> str:
        """Notebook path relative to the notebooks/ folder."""
        stem = self.module_name.rsplit(".", 1)[1]  # t01_tensor_creation
        number, name = _TOPIC_MODULE.match(stem).group(1), stem[4:]  # type: ignore[union-attr]
        folder = "core" if self.topic.group == "core" else f"ecosystem/{self.topic.group}"
        return f"{folder}/{number}_{name}.py"

    def demos(self) -> list[Callable]:
        return demos(self.module)


def _walk(package_name: str) -> Iterator[str]:
    package = importlib.import_module(package_name)
    for info in pkgutil.iter_modules(package.__path__):
        full = f"{package_name}.{info.name}"
        if info.ispkg:
            yield from _walk(full)
        elif _TOPIC_MODULE.match(info.name):
            yield full


@cache
def all_topics() -> tuple[TopicEntry, ...]:
    """Every topic in the package: core first, then each library, in number order.

    Topic modules must import cleanly even when their library is missing; they
    use `env.optional_import` for that, so discovery never needs the extras.
    """
    entries = []
    for root in ("torch_tour.core", "torch_tour.ecosystem"):
        for name in _walk(root):
            module = importlib.import_module(name)
            entries.append(TopicEntry(topic=module.TOPIC, module_name=name))
    ids = [e.topic.id for e in entries]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise RuntimeError(f"duplicate topic ids: {sorted(duplicates)}")
    return tuple(
        sorted(entries, key=lambda e: (e.topic.group != "core", e.topic.group, e.topic.number))
    )


# Standalone copies of the demos, written by tools/snippets.py. They live in the
# repository next to src/, so an installed wheel without the checkout has none.
SNIPPETS = Path(__file__).resolve().parents[2] / "snippets"


def snippet_stem(name: str) -> str:
    """File name (without .py) of a demo's standalone copy.

    `python profile.py` puts the script's folder first on sys.path, so a file
    named like an importable module (the standard library's `profile`) would
    shadow it. Such names get a `_demo` suffix.
    """
    if name in sys.stdlib_module_names or importlib.util.find_spec(name) is not None:
        return f"{name}_demo"
    return name


def snippet_file(fn: Callable) -> Path:
    """Where the standalone copy of a demo is (it may not exist)."""
    entry = next(e for e in all_topics() if e.module_name == fn.__module__)
    return SNIPPETS / entry.notebook.removesuffix(".py") / f"{snippet_stem(fn.__name__)}.py"


def get(topic_id: str) -> TopicEntry:
    for entry in all_topics():
        if entry.topic.id == topic_id:
            return entry
    raise KeyError(topic_id)


@cache
def doc_links() -> dict[str, str]:
    """API name -> official docs URL, generated by tools/audit_api.py from the
    libraries' Sphinx inventories. Shipped as data so the app works offline."""
    try:
        text = resources.files("torch_tour").joinpath("doc_links.json").read_text("utf-8")
    except FileNotFoundError:
        return {}
    return json.loads(text)


def _search_url(name: str) -> str:
    # Fallback for names without an inventory entry: the docs site search.
    return f"https://docs.pytorch.org/docs/stable/search.html?q={name}"
