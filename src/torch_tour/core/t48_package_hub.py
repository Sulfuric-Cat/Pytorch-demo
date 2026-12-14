"""core/48 · Packaging and hub.

A saved state_dict is only half a model: the class that reads it lives in your
source tree, which changes. torch.package puts the code and the weights into one
zip archive and loads them back in isolation from whatever is installed.
torch.hub is the lighter-weight way to share a model: a repository with a
hubconf.py whose functions build models, plus a download cache for weights.

Docs: https://docs.pytorch.org/docs/2.15/package.html
      https://docs.pytorch.org/docs/2.15/hub.html
      https://docs.pytorch.org/docs/2.15/model_zoo.html
"""

from __future__ import annotations

import contextlib
import hashlib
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
from torch.package import (
    EmptyMatchError,
    GlobGroup,
    PackageExporter,
    PackageImporter,
    PackagingError,
)
from torch.package.analyze import find_first_use_of_broken_modules, trace_dependencies

# The analyze package exports the other two helpers but not this one (its name
# is taken by the submodule); torch.package re-exports the function.
from torch.package.analyze.is_from_package import is_from_package

from torch_tour.env import Unavailable
from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/48",
    title="Packaging and hub",
    summary=(
        "Bundle a model's code and weights into one torch.package archive, decide per "
        "module whether to intern, extern, mock or deny it, load it back in isolation, "
        "and share models through a torch.hub repository and its download cache."
    ),
    apis=(
        Api("torch.package.PackageExporter"),
        Api("torch.package.PackageExporter.save_pickle"),
        Api("torch.package.PackageExporter.save_module"),
        Api("torch.package.PackageExporter.save_source_string"),
        Api("torch.package.PackageExporter.save_source_file"),
        Api("torch.package.PackageExporter.save_text"),
        Api("torch.package.PackageExporter.save_binary"),
        Api("torch.package.PackageExporter.intern"),
        Api("torch.package.PackageExporter.extern"),
        Api("torch.package.PackageExporter.mock"),
        Api("torch.package.PackageExporter.deny"),
        Api("torch.package.PackageExporter.interned_modules"),
        Api("torch.package.PackageExporter.externed_modules"),
        Api("torch.package.PackageExporter.mocked_modules"),
        Api("torch.package.PackageExporter.denied_modules"),
        Api("torch.package.PackageExporter.dependency_graph_string"),
        Api("torch.package.PackageExporter.all_paths"),
        Api("torch.package.PackageExporter.get_rdeps"),
        Api("torch.package.PackageExporter.add_dependency"),
        Api("torch.package.PackageExporter.get_unique_id"),
        Api("torch.package.PackageExporter.register_intern_hook"),
        Api("torch.package.PackageExporter.register_extern_hook"),
        Api("torch.package.PackageExporter.register_mock_hook"),
        Api("torch.package.PackageExporter.close"),
        Api("torch.package.PackageImporter"),
        Api("torch.package.PackageImporter.load_pickle"),
        Api("torch.package.PackageImporter.load_text"),
        Api("torch.package.PackageImporter.load_binary"),
        Api("torch.package.PackageImporter.import_module"),
        Api("torch.package.PackageImporter.file_structure"),
        Api("torch.package.PackageImporter.python_version"),
        Api("torch.package.PackageImporter.id"),
        Api("torch.package.Directory"),
        Api("torch.package.Directory.has_file"),
        Api("torch.package.PackagingError"),
        Api("torch.package.EmptyMatchError"),
        Api("torch.package.analyze.is_from_package.is_from_package"),
        Api(
            "torch.package.analyze.find_first_use_of_broken_modules.find_first_use_of_broken_modules"
        ),
        Api("torch.package.analyze.trace_dependencies.trace_dependencies"),
        Api("torch.hub.load"),
        Api("torch.hub.list"),
        Api("torch.hub.help"),
        Api("torch.hub.get_dir"),
        Api("torch.hub.set_dir"),
        Api("torch.hub.load_state_dict_from_url"),
        Api("torch.hub.download_url_to_file"),
        Api("torch.utils.model_zoo.load_url"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/package.html",
        "https://docs.pytorch.org/docs/2.15/hub.html",
        "https://docs.pytorch.org/docs/2.15/model_zoo.html",
    ),
)

# ---------------------------------------------------------------------------
# A tiny model project, written to a temporary folder by the demos
# ---------------------------------------------------------------------------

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


@demo("PackageExporter: code, weights and resources in one zip")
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


@demo("PackageImporter: load in isolation")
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


@demo("When export fails: deny, missing rules, empty patterns")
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


@demo("Patterns, dependency analysis and patching code")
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


@demo("Sharp edges of torch.package")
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


# ---------------------------------------------------------------------------
# torch.hub
# ---------------------------------------------------------------------------

_HUBCONF = textwrap.dedent(
    '''\
    # Packages the entrypoints need; hub checks they are importable first.
    dependencies = ["torch"]

    from tinyhub_models import mlp as _mlp


    def tiny_mlp(hidden: int = 8):
        """A two-layer perceptron: 4 features in, 2 class scores out.

        hidden (int): width of the hidden layer
        """
        return _mlp(hidden)


    def _helper():
        # Leading underscore: a helper, not listed by torch.hub.list().
        pass
    '''
)
_HUB_MODELS = (
    "from torch import nn\n\n\n"
    "def mlp(hidden):\n"
    "    return nn.Sequential(nn.Linear(4, hidden), nn.ReLU(), nn.Linear(hidden, 2))\n"
)


@demo("torch.hub with a local repository")
def hub_local_repo(hidden: int = 8) -> dict[str, Any]:
    """Load, list and describe hubconf.py entrypoints without any network access.

    hub.load(source="local") reads a folder directly. hub.list and hub.help only
    accept "owner/repo[:ref]", but they read a repository that is already in the
    hub cache, so the demo writes one there, under a temporary hub dir.
    """
    previous_dir = torch.hub.get_dir()
    stderr = io.StringIO()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            # Everything hub writes (repositories, weights, trusted_list) goes
            # under get_dir(). A temp dir keeps ~/.cache untouched.
            torch.hub.set_dir(tmp)
            # The cache folder name is <owner>_<repo>_<ref>, as after a download.
            repo = Path(tmp) / "demo_tinyhub_main"
            (repo / "tinyhub_models").mkdir(parents=True)
            (repo / "hubconf.py").write_text(_HUBCONF)
            (repo / "tinyhub_models" / "__init__.py").write_text(_HUB_MODELS)
            with contextlib.redirect_stderr(stderr):
                local = torch.hub.load(str(repo), "tiny_mlp", source="local", hidden=hidden)
                # trust_repo: True adds the repo to <hub_dir>/trusted_list
                # without asking. "check" (the default) asks with input() for
                # repos that are neither trusted nor already cached, which
                # would block a notebook; False always asks.
                entrypoints = torch.hub.list("demo/tinyhub:main", trust_repo=True, verbose=False)
                doc = torch.hub.help("demo/tinyhub:main", "tiny_mlp", trust_repo=True)
                cached = torch.hub.load(
                    "demo/tinyhub:main", "tiny_mlp", hidden=hidden, trust_repo=True, verbose=False
                )
            trusted = (Path(tmp) / "trusted_list").read_text().split()
            hub_dir_used = torch.hub.get_dir() == tmp
            # hubconf's own imports land in sys.modules like any import (the
            # "known limitations" of the docs): two repos with a same-named
            # subpackage would collide.
            leaked = sorted(m for m in sys.modules if m.split(".")[0] == "tinyhub_models")
    finally:
        # There is no public "unset": set_dir(previous) restores the same path.
        torch.hub.set_dir(previous_dir)
        for name in [m for m in sys.modules if m.split(".")[0] == "tinyhub_models"]:
            del sys.modules[name]
    return {
        "hub.load(source='local')": str(local),
        "parameters": sum(p.numel() for p in local.parameters()),
        "hub.list('demo/tinyhub:main')": entrypoints,
        "hub.help('demo/tinyhub:main', 'tiny_mlp')": doc.strip(),
        "same architecture from the cache": str(cached) == str(local),
        "get_dir() pointed at the temp dir": hub_dir_used,
        # An already-cached repo counts as trusted, so nothing was added.
        "trusted_list": trusted,
        "hub messages (stderr)": stderr.getvalue().strip(),
        "left in sys.modules by hubconf": leaked,
        "get_dir() restored": torch.hub.get_dir() == previous_dir,
    }


def _hashed_checkpoint(folder: Path, values: torch.Tensor) -> Path:
    """Save a state_dict under the name hub's check_hash expects: <name>-<sha256 prefix>.pth."""
    plain = folder / "weights.pth"
    torch.save({"weight": values}, plain)
    digest = hashlib.sha256(plain.read_bytes()).hexdigest()
    return plain.rename(folder / f"tiny-{digest[:10]}.pth")


@demo("The download cache, fed from a file:// URL")
def hub_weights_cache(n: int = 4) -> dict[str, Any]:
    """load_state_dict_from_url and download_url_to_file without the network.

    Both read any URL urllib can open. A file:// URL shows the caching and the
    hash check exactly as a real download would, but reads a local file.
    """
    previous_dir = torch.hub.get_dir()
    messages = io.StringIO()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            torch.hub.set_dir(Path(tmp) / "hub")
            checkpoint = _hashed_checkpoint(Path(tmp), torch.arange(float(n)))
            url = checkpoint.as_uri()
            # check_hash=True: the part after the last '-' in the file name
            # must be a prefix of the file's SHA-256. weights_only=True refuses
            # pickled code, which matters for files from the internet.
            # The "Downloading: ..." line goes to stdout even with progress=False.
            with contextlib.redirect_stdout(messages):
                state = torch.hub.load_state_dict_from_url(
                    url, check_hash=True, progress=False, weights_only=True
                )
            cache = Path(torch.hub.get_dir()) / "checkpoints"
            cached_files = sorted(p.name for p in cache.iterdir())
            # A second call finds the file in <hub_dir>/checkpoints and does
            # not fetch it again, even if the source has gone.
            checkpoint.unlink()
            again = torch.utils.model_zoo.load_url(url, progress=False, weights_only=True)
            # download_url_to_file only copies; hash_prefix verifies the bytes.
            target = Path(tmp) / "copy.pth"
            torch.hub.download_url_to_file(
                (cache / cached_files[0]).as_uri(), str(target), progress=False
            )
            try:
                torch.hub.download_url_to_file(
                    (cache / cached_files[0]).as_uri(),
                    str(Path(tmp) / "bad.pth"),
                    hash_prefix="0000000000",
                    progress=False,
                )
                mismatch = "no error"
            except RuntimeError as err:
                mismatch = f"RuntimeError: {str(err)[:80]}..."
            bad_left_behind = (Path(tmp) / "bad.pth").exists()
    finally:
        torch.hub.set_dir(previous_dir)
    return {
        "state_dict": {k: v.tolist() for k, v in state.items()},
        "message": messages.getvalue().strip(),
        "files in <hub_dir>/checkpoints": cached_files,
        "second call served from the cache": torch.equal(again["weight"], state["weight"]),
        # The page torch.utils.model_zoo says "Moved to torch.hub": same object.
        "model_zoo.load_url is hub.load_state_dict_from_url": (
            torch.utils.model_zoo.load_url is torch.hub.load_state_dict_from_url
        ),
        "download_url_to_file wrote": target.name,
        "wrong hash_prefix": mismatch,
        "file kept after a hash mismatch": bad_left_behind,
    }


# A 5 MB file from the torchvision model zoo; its name carries a hash prefix.
SMALL_WEIGHTS_URL = "https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth"


@demo("Downloading real weights (off unless you switch it on)", slow=True)
def hub_download(download: bool = False, url: str = SMALL_WEIGHTS_URL) -> dict[str, Any]:
    """Fetch a published checkpoint from the internet into a temporary cache.

    Off by default: tests and the notebook never touch the network unless the
    reader asks for it.
    """
    if not download:
        raise Unavailable(
            "Downloading is switched off.",
            "Turn on the download switch to fetch a 5 MB checkpoint.",
        )
    with tempfile.TemporaryDirectory() as tmp:
        # model_dir overrides <hub_dir>/checkpoints for this call only, so the
        # real cache is left alone and the file is deleted afterwards.
        with contextlib.redirect_stdout(io.StringIO()):
            state = torch.hub.load_state_dict_from_url(
                url, model_dir=tmp, check_hash=True, progress=False, weights_only=True
            )
        size = sum(p.stat().st_size for p in Path(tmp).iterdir())
    return {
        "url": url,
        "tensors": len(state),
        "parameters": sum(t.numel() for t in state.values()),
        "first keys": list(state)[:4],
        "file size (MB)": round(size / 1e6, 2),
    }
