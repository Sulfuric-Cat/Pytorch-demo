"""Patterns, dependency analysis and patching code

From torch-tour core/48, Packaging and hub. Runs on its own; needs torch.

Generated from src/torch_tour/core/t48_package_hub.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import Any

from torch.package import GlobGroup, PackageExporter, PackageImporter


def package_tools(pattern: str = "torch.*") -> dict[str, Any]:
    """The glob syntax of the rules, source that is not on disk, and resources read from code.

    save_source_string writes a module from a string, which is how you patch
    one module of a package without touching your source tree.
    """
    candidates = ["torch", "torch.nn", "torch.nn.functional", "torchvision.models", "numpy"]
    # GlobGroup is the class the exporter uses for every rule (it is in
    # torch.package but not in the API reference). '*' matches inside one
    # segment, '**' any number of whole segments.
    group = GlobGroup(pattern)
    matches = {name: group.matches(name) for name in candidates}

    buffer = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp:
        lab = Path(tmp) / "lab.py"
        # Packaged code can reach its own importer through the special module
        # torch_package_importer, or use importlib.resources.files().
        lab.write_text(
            "import importlib.resources\n"
            "import torch_package_importer\n"
            "import assets\n\n"
            "def note():\n"
            "    return torch_package_importer.load_text('assets', 'note.txt')\n\n"
            "def note_via_resources():\n"
            "    return importlib.resources.files(assets).joinpath('note.txt').read_text()\n"
        )
        # Without a with block, close() must be called by hand: it validates
        # the rules and writes the archive. Nothing is on disk before that.
        exporter = PackageExporter(buffer)
        try:
            exporter.save_source_file("lab", str(lab))
            # A module that exists only in the package. is_package=True makes it
            # a folder (assets/__init__.py) so resources can live inside.
            exporter.save_source_string("assets", "", is_package=True)
            exporter.save_text("assets", "note.txt", "read from inside the zip")
            exporter.save_source_string("shapes", "def area(w, h):\n    return w * h\n")
            # Replacing a module is just saving it again under the same name.
            exporter.save_source_string("shapes", "def area(w, h):\n    return 2 * w * h\n")
            # save_module copies an installed module by name. colorsys is a
            # tiny pure-Python stdlib module; interning stdlib is unusual but
            # shows that the file is copied into the zip.
            exporter.intern("colorsys")
            exporter.save_module("colorsys")
            # add_dependency applies the rules to a module without saving
            # anything yet: here it is externed implicitly (stdlib).
            exporter.add_dependency("json")
            # Handy for generated resource names that must not collide.
            unique = [exporter.get_unique_id(), exporter.get_unique_id()]
            # The DOT text lists edges only, so colorsys and json (no imports)
            # do not show. The import scan also keeps only modules it can find
            # in this environment: `assets` lives only in the package and is
            # not drawn, although lab imports it.
            graph = exporter.dependency_graph_string()
            # all_paths(src, dst) should return the DOT subgraph of every path
            # from src to dst. In torch 2.15 it walks the characters of the
            # names (set("lab") is {"l", "a", "b"}), so it fails for real names.
            try:
                paths = exporter.all_paths("lab", "assets")
            except ValueError as err:
                paths = f"ValueError: {err}"
        finally:
            exporter.close()
    importer = PackageImporter(io.BytesIO(buffer.getvalue()))
    lab_module = importer.import_module("lab")
    return {
        f"GlobGroup({pattern!r}).matches": matches,
        "dependency graph (DOT)": graph,
        "all_paths('lab', 'assets')": paths,
        "get_unique_id() twice": unique,
        "lab.note() via torch_package_importer": lab_module.note(),
        "lab.note_via_resources()": lab_module.note_via_resources(),
        "patched shapes.area(2, 3)": importer.import_module("shapes").area(2, 3),
        "colorsys copied into the zip": importer.file_structure().has_file("colorsys.py"),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(package_tools())
