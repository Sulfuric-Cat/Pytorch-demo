"""PackageImporter: load in isolation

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
from torch.package.analyze import find_first_use_of_broken_modules
from torch.package.analyze.is_from_package import is_from_package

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


def import_package(hidden: int = 8, seed: int = 0) -> dict[str, Any]:
    """Load the packaged model back and see how separate it is from your environment.

    Each PackageImporter is its own little module system: classes, module-level
    state and module names belong to that importer, not to sys.modules.
    """
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(3, 4, generator=gen)
    with _tiny_project() as net:
        torch.manual_seed(seed)
        original = net.TinyNet(hidden=hidden)
        package = _export(original)["bytes"]
        importer = PackageImporter(io.BytesIO(package))
        loaded = importer.load_pickle("model", "model.pkl")
        packaged_net = importer.import_module("tinymodels.net")
        in_environment = {
            # Same source, different class object: isinstance fails across the
            # boundary. Check behaviour (duck typing), not type identity.
            "type(loaded) is net.TinyNet": type(loaded) is net.TinyNet,
            "isinstance(loaded, net.TinyNet)": isinstance(loaded, net.TinyNet),
            "type(loaded) is packaged module's TinyNet": type(loaded) is packaged_net.TinyNet,
            # The environment's CREATED list saw one model; the packaged module
            # has its own list. Unpickling does not run __init__, so it is empty.
            "len(net.CREATED)": len(net.CREATED),
            "len(packaged CREATED)": len(packaged_net.CREATED),
        }
    # The project is gone from sys.path and sys.modules now; the package still
    # loads, because it carries the source of every interned module.
    second = PackageImporter(io.BytesIO(package))
    reloaded = second.load_pickle("model", "model.pkl")
    with torch.no_grad():
        same_output = torch.equal(original(x), loaded(x)) and torch.equal(loaded(x), reloaded(x))
    mocked = importer.import_module("tinymodels.debugtools")
    try:
        # Mocked modules import fine, but using anything from them raises.
        mocked.inspect(x)
        mock_call = "no error"
    except NotImplementedError as err:
        mock_call = f"NotImplementedError: {str(err)[:90]}..."
    return {
        **in_environment,
        "same outputs as the original": same_output,
        "is_from_package(loaded)": is_from_package(loaded),
        "is_from_package(original)": is_from_package(original),
        # Names are mangled with the importer's id, so a traceback says which
        # copy of the code ran.
        "type(loaded).__module__": type(loaded).__module__,
        "importer.id()": importer.id(),
        "second importer's id()": second.id(),
        "classes of two importers are the same object": type(loaded) is type(reloaded),
        "packaged module sees __torch_package__": hasattr(packaged_net, "__torch_package__"),
        "load_text": importer.load_text("model", "README.txt"),
        "load_binary": list(importer.load_binary("model", "labels.bin")),
        "load_pickle(example_input)": importer.load_pickle("model", "example_input.pkl").tolist(),
        "python_version() of the writer": importer.python_version(),
        "calling a mocked function": mock_call,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(import_package())
