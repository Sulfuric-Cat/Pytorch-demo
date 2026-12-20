"""PackageExporter: code, weights and resources in one zip

From torch-tour core/48, Packaging and hub. Runs on its own; needs torch.

Generated from src/torch_tour/core/t48_package_hub.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import sys
import tempfile
import textwrap
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
import torch.hub
import torch.utils.model_zoo
from torch.package import PackageExporter, PackageImporter, PackagingError
from torch.package.analyze import find_first_use_of_broken_modules, trace_dependencies

# Three modules, as a real project would have: the model, a helper it uses, and
# a debugging module it imports but never needs at inference time.
_SOURCES = {
    "tinymodels/__init__.py": "",
    "tinymodels/helpers.py": textwrap.dedent(
        """\
        import math


        def scale(x):
            return x * math.sqrt(2.0)
        """
    ),
    "tinymodels/debugtools.py": textwrap.dedent(
        """\
        import pdb


        def inspect(x):
            pdb.set_trace()
            return x
        """
    ),
    "tinymodels/net.py": textwrap.dedent(
        """\
        from torch import nn

        from tinymodels import debugtools
        from tinymodels.helpers import scale

        # Mutable module-level state: every PackageImporter gets its own copy.
        CREATED = []


        class TinyNet(nn.Module):
            def __init__(self, features=4, hidden=8):
                super().__init__()
                self.body = nn.Sequential(
                    nn.Linear(features, hidden), nn.Tanh(), nn.Linear(hidden, 2)
                )
                CREATED.append(self)

            def forward(self, x):
                return scale(self.body(x))

            def debug(self, x):
                return debugtools.inspect(x)
        """
    ),
}


@contextlib.contextmanager
def _tiny_project() -> Iterator[Any]:
    """Write `tinymodels` to a temp folder and make it importable, for this block only.

    torch.package reads source through the normal import system, so the code has
    to be importable while the package is written. Afterwards sys.path and
    sys.modules are put back, which also proves later that a package does not
    need the original source any more.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, text in _SOURCES.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        sys.path.insert(0, str(root))
        importlib.invalidate_caches()
        try:
            yield importlib.import_module("tinymodels.net")
        finally:
            sys.path.remove(str(root))
            sys.path_importer_cache.pop(str(root), None)
            for name in [m for m in sys.modules if m.split(".")[0] == "tinymodels"]:
                del sys.modules[name]


@contextlib.contextmanager
def _quiet_storage_warning() -> Iterator[None]:
    """torch.package pickles tensors through the deprecated TypedStorage API
    internally, which warns on every save_pickle of a tensor. The warning is
    about torch's own code, not yours, so it is filtered here."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="TypedStorage is deprecated")
        yield


def _export(model: torch.nn.Module, debug_action: str = "mock") -> dict[str, Any]:
    """Package `model` into bytes; return them with what the exporter reported."""
    buffer = io.BytesIO()
    hook_calls: list[str] = []
    result: dict[str, Any] = {"bytes": b"", "error": ""}
    try:
        with _quiet_storage_warning(), PackageExporter(buffer) as exporter:
            # Order matters: for each module the first matching rule wins, so
            # the narrow rule for debugtools comes before the broad intern.
            if debug_action == "mock":
                exporter.mock("tinymodels.debugtools")
            elif debug_action == "deny":
                exporter.deny("tinymodels.debugtools")
            exporter.intern("tinymodels.**")
            # torch and the standard library are externed implicitly; saying it
            # out loud documents the dependency and costs nothing.
            exporter.extern(["torch", "torch.**"])
            for action, register in (
                ("intern", exporter.register_intern_hook),
                ("extern", exporter.register_extern_hook),
                ("mock", exporter.register_mock_hook),
            ):
                # Hooks run at close(), once per module, in the order the graph
                # was built. Typical use: log or veto what ends up inside.
                register(lambda _exp, name, action=action: hook_calls.append(f"{action}: {name}"))

            # The model object: pickled, and every class its pickle refers to is
            # traced back to a module that then gets an action.
            exporter.save_pickle("model", "model.pkl", model)
            # Resources that travel with the code.
            exporter.save_text("model", "README.txt", "TinyNet: 4 features in, 2 scores out")
            exporter.save_binary("model", "labels.bin", bytes([0, 1]))
            exporter.save_pickle("model", "example_input.pkl", torch.ones(1, 4))
            result.update(
                interned=exporter.interned_modules(),
                externed=exporter.externed_modules(),
                mocked=exporter.mocked_modules(),
                denied=exporter.denied_modules(),
                dot=exporter.dependency_graph_string(),
                rdeps_of_helpers=exporter.get_rdeps("tinymodels.helpers"),
            )
        # Leaving the with block called close(), which validated the graph,
        # ran the hooks and wrote the zip.
    except PackagingError as err:
        result["error"] = str(err).strip()
        result["first use"] = find_first_use_of_broken_modules(err)
    result["bytes"] = buffer.getvalue()
    result["hooks"] = hook_calls
    return result


def export_package(debug_action: str = "mock", hidden: int = 8) -> dict[str, Any]:
    """Package a model whose class lives in a small project of three modules.

    `debug_action` decides what happens to the debugging module the model
    imports but never needs: "mock" replaces it with a stub, "intern" ships it,
    "deny" turns the dependency into an export error.
    """
    with _tiny_project() as net:
        model = net.TinyNet(hidden=hidden)
        exported = _export(model, debug_action)
        # The static scan above reads import statements. trace_dependencies
        # instead runs the callable and records the module of every Python
        # function it enters (C functions such as torch.tanh are not seen).
        traced = trace_dependencies(model, [(torch.ones(1, 4),)])
    out: dict[str, Any] = {"debug_action": debug_action, "trace_dependencies(model)": traced}
    if exported["error"]:
        out["PackagingError"] = exported["error"]
        out["find_first_use_of_broken_modules"] = exported["first use"]
        return out
    importer = PackageImporter(io.BytesIO(exported["bytes"]))
    tree = importer.file_structure()
    out.update(
        {
            "size (bytes)": len(exported["bytes"]),
            "interned": exported["interned"],
            "externed": exported["externed"],
            "mocked": exported["mocked"],
            # The graph in Graphviz DOT; "<model.model.pkl>" is the pickle itself.
            "dependency_graph_string()": exported["dot"],
            "get_rdeps('tinymodels.helpers')": exported["rdeps_of_helpers"],
            "hooks, in call order": exported["hooks"],
            # file_structure() returns a Directory whose str() is a tree.
            "file_structure()": str(tree),
            "has_file('tinymodels/net.py')": tree.has_file("tinymodels/net.py"),
            "has_file('tinymodels/debugtools.py')": tree.has_file("tinymodels/debugtools.py"),
            # .data/ is torch.package's own folder: tensor storages, version,
            # the list of extern modules. Its layout is private.
            "framework files": str(importer.file_structure(include=".data/**")),
        }
    )
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(export_package())
