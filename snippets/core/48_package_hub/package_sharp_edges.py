"""Sharp edges of torch.package

From torch-tour core/48, Packaging and hub. Runs on its own; needs only the standard library.

Generated from src/torch_tour/core/t48_package_hub.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations


def package_sharp_edges() -> list[dict[str, str]]:
    """What the docs warn about, with what to do instead."""
    return [
        {
            "edge": "pickle",
            "why": "load_pickle runs arbitrary code from the archive",
            "do": "only load packages you trust",
        },
        {
            "edge": "types are not shared",
            "why": "every importer creates its own copy of each class",
            "do": "duck typing or an explicit tag attribute instead of isinstance",
        },
        {
            "edge": "mutable module state",
            "why": "registries and caches at module level exist once per importer",
            "do": "avoid module-level state that code relies on being shared",
        },
        {
            "edge": "rules apply to whole modules",
            "why": "there is no way to package one class without the rest of its module",
            "do": "split large utility modules; import exactly what you use",
        },
        {
            "edge": "dynamic imports",
            "why": "importlib.import_module and most __import__ calls are not found",
            "do": "import statically, or add_dependency() by hand",
        },
        {
            "edge": "C extensions",
            "why": "only Python source can be interned",
            "do": "extern (or mock) compiled modules",
        },
        {
            "edge": "implicit extern",
            # Seen in export_package: math, collections and torch end up
            # externed without a rule.
            "why": "torch and the standard library (except sys and io) never need a rule",
            "do": "rules are needed for your code and third-party packages",
        },
        {
            "edge": "re-exporting a loaded object",
            "why": "the exporter cannot find mangled classes through sys",
            "do": "PackageExporter(f, importer=(package_importer, sys_importer))",
        },
        {
            "edge": "importlib.resources.read_text(pkg, name)",
            # Seen on Python 3.13: the package's resource reader does not accept
            # the errors= argument the stdlib now passes.
            "why": "fails inside packages on Python 3.13 with a TypeError",
            "do": "importlib.resources.files(pkg).joinpath(name).read_text()",
        },
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(package_sharp_edges())
