"""When export fails: deny, missing rules, empty patterns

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

from torch.package import EmptyMatchError, PackageExporter, PackagingError
from torch.package.analyze import find_first_use_of_broken_modules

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


def packaging_errors(debug: bool = False) -> list[dict[str, Any]]:
    """Three ways a PackageExporter refuses to write, and what the error tells you.

    Errors are collected while the dependency graph is built and raised together
    at close(), so one run lists every broken module, not just the first.
    `debug=True` adds the import path that pulled each broken module in.
    """
    rows = []
    with _tiny_project() as net:
        model = net.TinyNet()
        cases = {
            # deny before the broad intern: first matching rule wins.
            "deny('tinymodels.debugtools')": lambda e: (
                e.deny("tinymodels.debugtools"),
                e.intern("tinymodels.**"),
            ),
            # Only net.py has a rule; its two imports have none.
            "intern('tinymodels.net') only": lambda e: e.intern("tinymodels.net"),
            # allow_empty=False: the rule must match something, or close() fails.
            "extern('numpy', allow_empty=False)": lambda e: (
                e.intern("tinymodels.**"),
                e.extern("numpy", allow_empty=False),
            ),
        }
        for name, rules in cases.items():
            row: dict[str, Any] = {"rules": name}
            try:
                with _quiet_storage_warning(), PackageExporter(io.BytesIO(), debug=debug) as e:
                    rules(e)
                    e.save_pickle("model", "model.pkl", model)
                row["error"] = "none: the package was written"
            except PackagingError as err:
                row["error"] = f"PackagingError: {str(err).strip()}"
                # The first path from the saved object to each broken module.
                row["first use"] = {
                    k: " -> ".join(v) for k, v in find_first_use_of_broken_modules(err).items()
                }
            except EmptyMatchError as err:
                row["error"] = f"EmptyMatchError: {err}"
            rows.append(row)
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(packaging_errors())
