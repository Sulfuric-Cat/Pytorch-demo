"""Compare what the topics demonstrate with what the official docs document.

Every library publishes a Sphinx inventory (`objects.inv`) listing each documented
object and the page it lives on. This tool downloads those inventories and:

1. checks that every API a topic lists really exists (in the docs or the package);
2. writes `src/torch_tour/doc_links.json`, so the app can link each API to its
   official page without network access;
3. reports, per library, how many documented objects the topics declare, and
   lists the ones no topic declares yet (`--gaps LIBRARY`).

Usage:
    uv run python tools/audit_api.py                 # summary + rewrite doc_links.json
    uv run python tools/audit_api.py --gaps torch    # documented but not yet declared
    uv run python tools/audit_api.py --list torch.fft  # documented names under a prefix
    uv run python tools/audit_api.py --check         # exit 1 if a listed API does not exist

Needs network access for the first run; inventories are cached in .cache/inventories.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import urllib.request
import zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "inventories"
LINKS = ROOT / "src" / "torch_tour" / "doc_links.json"

# Library -> base URL of the API reference used in docs/coverage.md.
INVENTORIES = {
    "torch": "https://docs.pytorch.org/docs/2.15/",
    "torchvision": "https://docs.pytorch.org/vision/stable/",
    "torchaudio": "https://docs.pytorch.org/audio/stable/",
    "torchao": "https://docs.pytorch.org/ao/stable/",
    "torchdata": "https://meta-pytorch.org/data/main/",
    "torchcodec": "https://meta-pytorch.org/torchcodec/stable/",
    "torchrec": "https://meta-pytorch.org/torchrec/",
    "torchrl": "https://docs.pytorch.org/rl/stable/",
    "tensordict": "https://docs.pytorch.org/tensordict/stable/",
    "executorch": "https://docs.pytorch.org/executorch/stable/",
    "captum": "https://captum.ai/api/",
    # Opacus publishes no inventory; its topics link to the API pages by hand.
}

# Documented names that docs/coverage.md excludes (deprecated or legacy) or skips
# as a whole. They are left out of the gap report so it lists only real gaps.
NOT_COUNTED = (
    "torch.jit", "torch.ao.", "torch.quantization", "torch.cuda.amp", "torch.autograd.profiler",
    "torch.autograd.Variable", "torch.utils.mobile_optimizer", "torch.utils.jit", "torch.mtia",
    "torch.distributed.fsdp.FullyShardedDataParallel", "torch.distributed.launch",
    "torch.nn.quantized", "torch.nn.qat", "torch.nn.intrinsic", "torch.nn.quantizable",
    "torch.fx.experimental.unification", "torch.fx.experimental.migrate_gradual_types",
    "torchvision.io", "torchvision.transforms.functional", "torchvision.transforms.transforms",
    "torchvision.transforms.autoaugment", "torchvision.models.quantization",
)  # fmt: skip

OBJECT_ROLES = (
    "py:class",
    "py:function",
    "py:data",
    "py:exception",
    "py:method",
    "py:attribute",
    "py:property",
    "py:module",
)
COUNTED_ROLES = ("py:class", "py:function", "py:exception")


def load_inventory(library: str, refresh: bool = False) -> dict[str, tuple[str, str]]:
    """name -> (role, absolute URL) for one library."""
    base = INVENTORIES[library]
    cached = CACHE / f"{library}.json"
    if cached.exists() and not refresh:
        return {k: tuple(v) for k, v in json.loads(cached.read_text("utf-8")).items()}
    request = urllib.request.Request(base + "objects.inv", headers={"User-Agent": "docs-reader"})
    raw = urllib.request.urlopen(request, timeout=60).read()
    # Format: four text header lines, then zlib-compressed "name role priority uri display" lines.
    body = raw.split(b"\n", 4)[4]
    objects: dict[str, tuple[str, str]] = {}
    for line in zlib.decompress(body).decode("utf-8", "replace").splitlines():
        parts = line.split(None, 4)
        if len(parts) < 4 or parts[1] not in OBJECT_ROLES:
            continue
        name, role, _priority, uri = parts[:4]
        if uri.endswith("$"):  # "$" is shorthand for "same as the name"
            uri = uri[:-1] + name
        # Some projects list an object twice, under its public and its private
        # path. Keep the first, which is the public one.
        objects.setdefault(name, (role, base + uri))
    CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(objects), "utf-8")
    return objects


def _is_declared_field(cls: object, attr: str) -> bool:
    """Is `attr` a dataclass field or class annotation of `cls` (or a base class)?"""
    if not isinstance(cls, type):
        return False
    for klass in cls.__mro__:
        if attr in getattr(klass, "__dataclass_fields__", {}) or attr in vars(klass).get(
            "__annotations__", {}
        ):
            return True
    return False


_RESOLVED: dict[str, object] = {}


def resolve(name: str) -> object | None:
    """The object a dotted name refers to, or None if it cannot be imported."""
    if name not in _RESOLVED:
        obj = None
        parts = name.split(".")
        for cut in range(len(parts), 0, -1):
            try:
                obj = importlib.import_module(".".join(parts[:cut]))
            except Exception:
                continue
            try:
                for attr in parts[cut:]:
                    obj = getattr(obj, attr)
            except Exception:
                obj = None
            break
        _RESOLVED[name] = obj
    return _RESOLVED[name]


def exists_in_package(name: str) -> bool:
    """Can `name` be imported and resolved in the installed packages?"""
    parts = name.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except Exception:
            continue
        rest = parts[cut:]
        try:
            for i, attr in enumerate(rest):
                if not hasattr(obj, attr) and i == len(rest) - 1 and _is_declared_field(obj, attr):
                    # A dataclass field or annotated attribute without a default
                    # exists on instances only, yet the docs list it on the class.
                    return True
                obj = getattr(obj, attr)
        except AttributeError:
            return False
        except Exception:
            return True  # present, but needs an optional dependency to load
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--gaps", metavar="LIBRARY", help="list documented objects no topic declares"
    )
    parser.add_argument(
        "--check", action="store_true", help="only verify listed APIs; do not write files"
    )
    parser.add_argument("--refresh", action="store_true", help="download the inventories again")
    parser.add_argument("--list", metavar="PREFIX", help="list documented names under a prefix")
    args = parser.parse_args()

    if args.list:
        # Works without importing any topic: handy while topics are being written.
        inventory = load_inventory(args.list.split(".")[0], args.refresh)
        names = sorted(
            name
            for name, (role, _url) in inventory.items()
            if (name == args.list or name.startswith(args.list + ".")) and role != "py:module"
        )
        for name in names:
            print(f"{inventory[name][0][3:]:10} {name}")
        print(f"{len(names)} documented names under {args.list}", file=sys.stderr)
        return 0

    sys.path.insert(0, str(ROOT / "src"))
    from torch_tour import registry

    inventories: dict[str, dict[str, tuple[str, str]]] = {}
    for library in INVENTORIES:
        try:
            inventories[library] = load_inventory(library, args.refresh)
        except Exception as err:
            print(f"warning: no inventory for {library}: {err}", file=sys.stderr)
            inventories[library] = {}

    declared: dict[str, set[str]] = {library: set() for library in INVENTORIES}
    links: dict[str, str] = {}
    unknown: list[str] = []
    for entry in registry.all_topics():
        for api in entry.topic.apis:
            library = api.name.split(".")[0]
            found = inventories.get(library, {}).get(api.name)
            if found:
                links[api.name] = found[1]
                declared.setdefault(library, set()).add(api.name)
            elif exists_in_package(api.name):
                declared.setdefault(library, set()).add(
                    api.name
                )  # real, but not in the docs inventory
            else:
                unknown.append(f"{entry.topic.id}: {api.name}")

    # "documented" counts distinct objects, so aliases of one object count once.
    print(f"{'library':12} {'documented':>10} {'declared':>9} {'share':>6}")
    for library, inventory in inventories.items():
        documented = {
            name
            for name, (role, _url) in inventory.items()
            if role in COUNTED_ROLES
            and not name.startswith(NOT_COUNTED)
            and not any(part.startswith("_") for part in name.split("."))
        }
        # The docs often list one object under several paths (torch.nn.ELU and
        # torch.nn.modules.activation.ELU, torch.einsum and torch.functional.einsum).
        # Count each object once: by identity where the name can be imported.
        declared_ids = {id(obj) for obj in map(resolve, declared[library]) if obj is not None}
        groups: dict[object, set[str]] = {}
        for name in documented:
            obj = resolve(name)
            groups.setdefault(id(obj) if obj is not None else name, set()).add(name)
        covered = {
            key for key, names in groups.items() if key in declared_ids or names & declared[library]
        }
        share = f"{100 * len(covered) / len(groups):.0f}%" if groups else "-"
        print(f"{library:12} {len(groups):>10} {len(covered):>9} {share:>6}")
        if args.gaps == library:
            # One representative name per uncovered object, the shortest path.
            missing = sorted(
                min(names, key=lambda n: (n.count("."), n))
                for key, names in groups.items()
                if key not in covered
            )
            by_module = Counter(".".join(name.split(".")[:2]) for name in missing)
            print(
                f"\n{len(missing)} documented objects of {library} are not declared by any topic:"
            )
            for module, count in sorted(by_module.items()):
                names = [
                    n.split(".", 2)[-1] for n in missing if ".".join(n.split(".")[:2]) == module
                ]
                print(
                    f"  {module} ({count}): {', '.join(names[:12])}{' ...' if count > 12 else ''}"
                )

    if unknown:
        print("\nListed by a topic but found in neither the docs nor the package:")
        for item in unknown:
            print("  " + item)
        return 1
    if not args.check:
        LINKS.write_text(json.dumps(dict(sorted(links.items())), indent=1) + "\n", "utf-8")
        print(f"\nwrote {len(links)} links to {LINKS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
