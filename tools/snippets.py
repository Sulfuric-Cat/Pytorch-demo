"""Write every demo as a standalone, copy-paste-ready script under snippets/.

A demo in src/torch_tour is written for reading next to its output: it calls
helpers defined elsewhere in its module or in other torch_tour modules, and it
carries a @demo decorator. This tool assembles, for each demo, one file that
runs on its own with only torch and the demo's libraries installed:

- the demo function and every definition it uses, transitively, copied as
  source text so that comments and formatting survive;
- helpers from other torch_tour modules inlined the same way, with
  `data.moons(...)` rewritten to `moons(...)`;
- `x = optional_import("lib")` turned into a plain `import lib as x`;
- capability checks (`require("compiler")`) kept, together with exactly the
  probes they name, so the snippet behaves as the demo does;
- the @demo decorator removed and a `__main__` block that prints the result.

Usage:
    uv run --no-sync python tools/snippets.py            # write snippets/
    uv run --no-sync python tools/snippets.py --check    # fail if snippets/ is stale
    uv run --no-sync python tools/snippets.py core/01    # only some topics

Do not edit files in snippets/ by hand: edit the topic module and run this tool.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "snippets"
PROJECT = "torch_tour"
BUILTINS = set(dir(builtins)) | {"__name__", "__file__", "__doc__"}
# Calls whose string arguments name a capability probe in torch_tour.env.
CAPABILITY_CALLS = {"capability", "require", "missing"}


class SnippetError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Scope analysis: which names in a statement refer to module-level bindings
# ---------------------------------------------------------------------------


def _bound_in(body: list[ast.stmt] | ast.expr, args: ast.arguments | None) -> set[str]:
    """Names a function (or lambda) binds locally: parameters and every name
    stored in its body, not counting nested functions' and classes' bodies."""
    names: set[str] = set()
    if args is not None:
        for a in (*args.posonlyargs, *args.args, *args.kwonlyargs):
            names.add(a.arg)
        if args.vararg:
            names.add(args.vararg.arg)
        if args.kwarg:
            names.add(args.kwarg.arg)
    todo = list(body) if isinstance(body, list) else [body]
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            todo.extend(node.decorator_list)
            continue
        if isinstance(
            node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        ):
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".")[0])
        elif (isinstance(node, ast.ExceptHandler) and node.name) or (
            isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name
        ):
            names.add(node.name)
        todo.extend(ast.iter_child_nodes(node))
    return names


@dataclass
class Uses:
    names: dict[str, list[ast.Name]] = field(default_factory=dict)
    # `alias.attr` where alias is a free name: candidates for module rewriting.
    attributes: list[ast.Attribute] = field(default_factory=list)


def free_uses(node: ast.AST, skip: set[int] | None = None) -> Uses:
    """Names a top-level statement reads from module scope."""
    uses = Uses()
    skip = skip or set()

    def visible(name: str, frames: list[set[str]]) -> bool:
        return any(name in frame for frame in frames)

    def visit(n: ast.AST, frames: list[set[str]]) -> None:
        if id(n) in skip:
            return
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in n.decorator_list:
                visit(d, frames)
            visit_args(n.args, frames)
            if n.returns:
                visit(n.returns, frames)
            inner = [*frames, _bound_in(n.body, n.args)]
            for s in n.body:
                visit(s, inner)
            return
        if isinstance(n, ast.Lambda):
            visit_args(n.args, frames)
            visit(n.body, [*frames, _bound_in(n.body, n.args)])
            return
        if isinstance(n, ast.ClassDef):
            for d in (*n.decorator_list, *n.bases, *(k.value for k in n.keywords)):
                visit(d, frames)
            class_frame = _bound_in(n.body, None)
            for s in n.body:
                # Methods do not see class-level names; class-level code does.
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    visit(s, frames)
                else:
                    visit(s, [*frames, class_frame])
            return
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            targets = set()
            for g in n.generators:
                targets |= {t.id for t in ast.walk(g.target) if isinstance(t, ast.Name)}
            inner = [*frames, targets]
            for child in ast.iter_child_nodes(n):
                visit(child, inner)
            return
        if (
            isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name)
            and isinstance(n.value.ctx, ast.Load)
            and not visible(n.value.id, frames)
        ):
            uses.attributes.append(n)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            if not visible(n.id, frames):
                uses.names.setdefault(n.id, []).append(n)
            return
        for child in ast.iter_child_nodes(n):
            visit(child, frames)

    def visit_args(a: ast.arguments, frames: list[set[str]]) -> None:
        for d in (*a.defaults, *(d for d in a.kw_defaults if d is not None)):
            visit(d, frames)
        for arg in (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg):
            if arg is not None and arg.annotation is not None:
                visit(arg.annotation, frames)

    visit(node, [])
    return uses


# ---------------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------------


@dataclass
class Import:
    """One external binding: `import a.b as c` or `from a import b as c`."""

    module: str
    name: str | None  # None for `import module`
    asname: str | None  # None when the statement has no `as`

    def render(self) -> str:
        alias = f" as {self.asname}" if self.asname else ""
        if self.name is None:
            return f"import {self.module}{alias}"
        return f"from {self.module} import {self.name}{alias}"


@dataclass
class ProjectName:
    module: str
    name: str


@dataclass
class ProjectModule:
    module: str


@dataclass
class Stmt:
    index: int
    node: ast.stmt
    provides: set[str]


class Module:
    def __init__(self, name: str) -> None:
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            raise SnippetError(f"cannot find module {name}")
        self.name = name
        self.path = Path(spec.origin)
        self.text = self.path.read_text(encoding="utf-8")
        self.lines = self.text.splitlines()
        self.tree = ast.parse(self.text)
        self.stmts: list[Stmt] = []
        self.bindings: dict[str, list[Import] | ProjectName | ProjectModule | int] = {}
        for index, node in enumerate(self.tree.body):
            self._index(index, node)

    def _index(self, index: int, node: ast.stmt) -> None:
        if isinstance(node, ast.ImportFrom):
            if node.module == "__future__":
                return
            for alias in node.names:
                asname = alias.asname or alias.name
                full = f"{node.module}.{alias.name}"
                if node.module and node.module.split(".")[0] == PROJECT:
                    if _is_module(full):
                        self.bindings[asname] = ProjectModule(full)
                    else:
                        self.bindings[asname] = ProjectName(node.module, alias.name)
                else:
                    imp = Import(node.module or "", alias.name, alias.asname)
                    self._add_import(asname, imp)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == PROJECT:
                    if alias.asname:
                        self.bindings[alias.asname] = ProjectModule(alias.name)
                    continue
                # `import a.b` binds `a`; keep every such import of that name.
                bound = alias.asname or alias.name.split(".")[0]
                self._add_import(bound, Import(alias.name, None, alias.asname))
            return
        # x = optional_import("lib") becomes a plain import in a snippet.
        lib = _optional_import(node)
        if lib is not None:
            target = node.targets[0].id  # type: ignore[attr-defined]
            self.bindings[target] = [Import(lib, None, None if target == lib else target)]
            return
        provides = _provides(node)
        stmt = Stmt(index, node, provides)
        self.stmts.append(stmt)
        for name in provides:
            self.bindings[name] = index

    def _add_import(self, name: str, imp: Import) -> None:
        current = self.bindings.get(name)
        if isinstance(current, list):
            current.append(imp)
        else:
            self.bindings[name] = [imp]

    def stmt(self, index: int) -> Stmt:
        return next(s for s in self.stmts if s.index == index)

    def segment(self, stmt: Stmt) -> tuple[int, int]:
        """1-based first and last line of a statement, with its decorators and
        the comment block directly above it."""
        node = stmt.node
        first = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
        while first > 1 and self.lines[first - 2].lstrip().startswith("#"):
            first -= 1
        return first, node.end_lineno or node.lineno


def _is_module(name: str) -> bool:
    try:
        spec = importlib.util.find_spec(name)
    except ModuleNotFoundError:  # the parent is a module, not a package
        return False
    return spec is not None and spec.origin is not None and spec.origin.endswith(".py")


def _optional_import(node: ast.stmt) -> str | None:
    if (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "optional_import"
        and len(node.value.args) == 1
        and isinstance(node.value.args[0], ast.Constant)
    ):
        return str(node.value.args[0].value)
    return None


def _provides(node: ast.stmt) -> set[str]:
    """Module-level names a statement binds."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    names: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n is not node:
            names.add(n.name)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            names.add(n.id)
    return names


def _all_locals(node: ast.stmt) -> set[str]:
    """Every name bound locally in any function or lambda inside a statement."""
    names: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            names |= _bound_in(n.body, n.args)
    return names


def _is_demo_decorator(d: ast.expr) -> bool:
    target = d.func if isinstance(d, ast.Call) else d
    return isinstance(target, ast.Name) and target.id == "demo"


def _probe_name(node: ast.stmt) -> str | None:
    for d in getattr(node, "decorator_list", []):
        if (
            isinstance(d, ast.Call)
            and isinstance(d.func, ast.Name)
            and d.func.id == "probe"
            and d.args
            and isinstance(d.args[0], ast.Constant)
        ):
            return str(d.args[0].value)
    return None


# ---------------------------------------------------------------------------
# Assembling one snippet
# ---------------------------------------------------------------------------


class Builder:
    def __init__(self, modules: dict[str, Module]) -> None:
        self.modules = modules
        self.included: dict[tuple[str, int], None] = {}  # ordered set of (module, stmt index)
        self.imports: dict[str, Import] = {}  # rendered text -> import
        self.edits: dict[tuple[str, int], list[tuple[ast.AST, str]]] = {}
        self.aliases: list[str] = []  # `name = other` lines for renamed imports
        self.owner: dict[str, tuple[str, int]] = {}  # snippet name -> where it is defined
        self.module_order: list[str] = []

    def module(self, name: str) -> Module:
        if name not in self.modules:
            self.modules[name] = Module(name)
        return self.modules[name]

    def need(self, module: str, name: str, user: tuple[str, int] | None) -> str:
        """Make `name` (as bound in `module`) available; return its snippet name."""
        mod = self.module(module)
        binding = mod.bindings.get(name)
        if binding is None:
            if name in BUILTINS:
                return name
            raise SnippetError(f"{module}: cannot resolve {name!r}")
        if isinstance(binding, list):
            for imp in binding:
                self.imports.setdefault(imp.render(), imp)
            return name
        if isinstance(binding, ProjectModule):
            raise SnippetError(f"{module}: module {name!r} used without an attribute")
        if isinstance(binding, ProjectName):
            inner = self.need(binding.module, binding.name, user)
            if inner != name:
                # `from torch_tour.x import a as b`: keep the caller's spelling.
                line = f"{name} = {inner}"
                if line not in self.aliases:
                    self.aliases.append(line)
            return name
        self.include(module, binding)
        return name

    def include(self, module: str, index: int) -> None:
        key = (module, index)
        if key in self.included:
            return
        mod = self.module(module)
        stmt = mod.stmt(index)
        for name in stmt.provides:
            other = self.owner.get(name)
            if other is not None and other != key:
                raise SnippetError(
                    f"name clash: {name!r} is defined in {other[0]} and {module}; "
                    "rename one of them"
                )
            self.owner[name] = key
        self.included[key] = None
        skip = {id(d) for d in getattr(stmt.node, "decorator_list", []) if _is_demo_decorator(d)}
        uses = free_uses(stmt.node, skip)
        rewritten: set[int] = set()
        local = _all_locals(stmt.node)
        for attr in uses.attributes:
            binding = mod.bindings.get(attr.value.id)  # type: ignore[attr-defined]
            if isinstance(binding, ProjectModule):
                if attr.attr in local:
                    raise SnippetError(
                        f"{module}: `{attr.value.id}.{attr.attr}` would become "  # type: ignore[attr-defined]
                        f"`{attr.attr}`, which a local variable there shadows; rename it"
                    )
                target = self.need(binding.module, attr.attr, key)
                self.edits.setdefault(key, []).append((attr, target))
                rewritten.add(id(attr.value))
        for name, nodes in uses.names.items():
            if all(id(n) in rewritten for n in nodes):
                continue
            if name in stmt.provides and not isinstance(
                stmt.node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            if name in stmt.provides:
                continue  # recursion or a class referring to itself
            self.need(module, name, key)
        self._probes(module, stmt)
        if module not in self.module_order:
            self.module_order.append(module)

    def _probes(self, module: str, stmt: Stmt) -> None:
        """`require("compiler")` needs the probe registered under "compiler"."""
        mod = self.module(module)
        for n in ast.walk(stmt.node):
            if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)):
                continue
            if n.func.id not in CAPABILITY_CALLS:
                continue
            binding = mod.bindings.get(n.func.id)
            env_module = binding.module if isinstance(binding, ProjectName) else module
            if not env_module.endswith(".env"):
                continue
            env = self.module(env_module)
            for arg in n.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    if arg.value.startswith("lib:"):
                        continue
                    found = [s for s in env.stmts if _probe_name(s.node) == arg.value]
                    if not found:
                        raise SnippetError(f"unknown capability {arg.value!r}")
                    self.include(env_module, found[0].index)

    def side_effects(self) -> None:
        """Statements that bind nothing but act on included names (registering
        an operator on an included library object, filling an included dict)."""
        changed = True
        while changed:
            changed = False
            for module in list(self.module_order):
                mod = self.module(module)
                provided = {
                    n for (m, i) in self.included if m == module for n in mod.stmt(i).provides
                }
                for stmt in mod.stmts:
                    if (module, stmt.index) in self.included:
                        continue
                    if stmt.provides:
                        if self._registers(mod, stmt, provided):
                            self.include(module, stmt.index)
                            changed = True
                        continue
                    if isinstance(stmt.node, ast.Expr) and isinstance(
                        stmt.node.value, ast.Constant
                    ):
                        continue  # docstring
                    if set(free_uses(stmt.node).names) & provided:
                        self.include(module, stmt.index)
                        changed = True

    def _registers(self, mod: Module, stmt: Stmt, provided: set[str]) -> bool:
        """A decorated def that nothing calls but whose decorator records it on an
        included object: `@implements(torch.add)` filling `Interval.handled`, or
        `@op.register_fake`. The decorator uses an included name, either itself
        or through a module-level helper whose body does."""
        decorators = [
            d for d in getattr(stmt.node, "decorator_list", []) if not _is_demo_decorator(d)
        ]
        for d in decorators:
            names = set(free_uses(d).names)
            if names & provided:
                return True
            for name in names:
                index = mod.bindings.get(name)
                if isinstance(index, int) and index != stmt.index:
                    helper = mod.stmt(index).node
                    if set(free_uses(helper).names) & provided:
                        return True
        return False

    def render_body(self) -> str:
        parts: list[str] = []
        for module in self._ordered_modules():
            mod = self.module(module)
            keys = sorted(i for (m, i) in self.included if m == module)
            for index in keys:
                stmt = mod.stmt(index)
                parts.append(self._render_stmt(mod, stmt, self.edits.get((module, index), [])))
        if self.aliases:
            parts.append("\n".join(self.aliases))
        return "\n\n\n".join(parts)

    def _ordered_modules(self) -> list[str]:
        """Modules whose definitions others use come first."""
        deps: dict[str, set[str]] = {m: set() for m in self.module_order}
        for module in self.module_order:
            mod = self.module(module)
            for binding in mod.bindings.values():
                target = (
                    binding.module if isinstance(binding, (ProjectName, ProjectModule)) else None
                )
                if target in deps and target != module:
                    deps[module].add(target)
        ordered: list[str] = []
        seen: set[str] = set()

        def visit(m: str) -> None:
            if m in seen:
                return
            seen.add(m)
            for d in sorted(deps[m]):
                visit(d)
            ordered.append(m)

        for m in self.module_order:
            visit(m)
        return ordered

    def _render_stmt(self, mod: Module, stmt: Stmt, edits: list[tuple[ast.AST, str]]) -> str:
        first, last = mod.segment(stmt)
        lines = mod.lines[first - 1 : last]
        # Text edits, applied from the end so earlier offsets stay valid.
        for node, text in sorted(edits, key=lambda e: (e[0].lineno, e[0].col_offset), reverse=True):
            row, end_row = node.lineno - first, node.end_lineno - first  # type: ignore[operator]
            if row != end_row:
                raise SnippetError(f"{mod.name}: multi-line attribute at line {node.lineno}")
            line = lines[row]
            lines[row] = line[: node.col_offset] + text + line[node.end_col_offset :]
        drop: set[int] = set()
        for d in getattr(stmt.node, "decorator_list", []):
            if _is_demo_decorator(d):
                drop |= set(range(d.lineno - first, d.end_lineno - first + 1))  # type: ignore[operator]
        return "\n".join(line for i, line in enumerate(lines) if i not in drop)


@dataclass
class Snippet:
    path: Path  # relative to snippets/
    text: str


def build(entry: object, fn: object, modules: dict[str, Module]) -> Snippet:
    """One standalone script for one demo."""
    module_name = fn.__module__  # type: ignore[attr-defined]
    builder = Builder(modules)
    mod = builder.module(module_name)
    index = mod.bindings[fn.__name__]  # type: ignore[attr-defined]
    assert isinstance(index, int)
    builder.include(module_name, index)
    builder.side_effects()
    body = builder.render_body()

    info = fn.__demo__  # type: ignore[attr-defined]
    topic = entry.topic  # type: ignore[attr-defined]
    roots = sorted({i.module.split(".")[0] for i in builder.imports.values()})
    third_party = [r for r in roots if r not in sys.stdlib_module_names]
    source = mod.path.relative_to(ROOT).as_posix()
    header = (
        f'"""{info.title}\n\n'
        f"From torch-tour {topic.id}, {topic.title}. Runs on its own; needs "
        f"{', '.join(third_party) or 'only the standard library'}.\n\n"
        f"Generated from {source} by tools/snippets.py. Edit that file, not this one.\n"
        '"""'
    )
    imports = "\n".join(["from __future__ import annotations", *sorted(builder.imports)])
    call = f"{fn.__name__}()"  # type: ignore[attr-defined]
    if _is_generator(mod.stmt(index).node):
        main = (
            "    # The demo is a generator: it yields as it goes. Print the last result.\n"
            f"    *_, result = {call}\n"
            "    pprint(result)"
        )
    else:
        main = f"    pprint({call})"
    text = (
        f"{header}\n\n{imports}\n\n\n{body}\n\n\n"
        f'if __name__ == "__main__":\n    from pprint import pprint\n\n{main}\n'
    )
    from torch_tour.registry import snippet_stem

    folder = entry.notebook.removesuffix(".py")  # type: ignore[attr-defined]
    return Snippet(Path(folder) / f"{snippet_stem(fn.__name__)}.py", text)  # type: ignore[attr-defined]


def _is_generator(node: ast.stmt) -> bool:
    todo = list(ast.iter_child_nodes(node))
    while todo:
        n = todo.pop()
        if isinstance(n, (ast.Yield, ast.YieldFrom)):
            return True
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        todo.extend(ast.iter_child_nodes(n))
    return False


# ---------------------------------------------------------------------------
# Writing and checking
# ---------------------------------------------------------------------------


def generate(target: Path, topics: list[str] | None = None) -> list[str]:
    """Write snippets into `target`; return the errors (one per demo that failed)."""
    sys.path.insert(0, str(ROOT / "src"))
    from torch_tour import registry

    modules: dict[str, Module] = {}
    errors: list[str] = []
    written: list[Path] = []
    for entry in registry.all_topics():
        if topics and entry.topic.id not in topics:
            continue
        for fn in entry.demos():
            try:
                snippet = build(entry, fn, modules)
            except SnippetError as err:
                errors.append(f"{entry.topic.id}::{fn.__name__}: {err}")
                continue
            path = target / snippet.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(snippet.text, encoding="utf-8", newline="\n")
            written.append(path)
    if written:
        _tidy(target)
    return errors


def _tidy(target: Path) -> None:
    """Sort the imports, drop unused ones and format, with the project's ruff rules."""
    config = ["--config", str(ROOT / "pyproject.toml")]
    ruff = [sys.executable, "-m", "ruff"]
    subprocess.run(
        [*ruff, "check", "--quiet", "--fix", "--select", "I,F401", *config, str(target)],
        check=False,
        capture_output=True,
    )
    subprocess.run([*ruff, "format", "--quiet", *config, str(target)], check=True)


def _same_tree(a: Path, b: Path) -> list[str]:
    """Paths that differ between two folders (missing, extra or changed files)."""
    left = {p.relative_to(a).as_posix() for p in a.rglob("*.py")}
    right = {p.relative_to(b).as_posix() for p in b.rglob("*.py")}
    differ = sorted(left ^ right)
    for name in sorted(left & right):
        # Text, not bytes: a Windows checkout may have turned LF into CRLF.
        if (a / name).read_text(encoding="utf-8") != (b / name).read_text(encoding="utf-8"):
            differ.append(name)
    return differ


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("topics", nargs="*", help="topic ids such as core/01 (default: all)")
    parser.add_argument("--check", action="store_true", help="fail if snippets/ is out of date")
    args = parser.parse_args()
    if args.check:
        with tempfile.TemporaryDirectory() as tmp:
            errors = generate(Path(tmp), args.topics or None)
            differ = [] if args.topics else _same_tree(Path(tmp), OUT)
        for line in errors:
            print("error:", line)
        for name in differ:
            print("out of date:", name)
        if differ:
            print("Run `uv run --no-sync python tools/snippets.py` to update snippets/.")
        return 1 if errors or differ else 0
    if not args.topics and OUT.exists():
        shutil.rmtree(OUT)
    errors = generate(OUT, args.topics or None)
    for line in errors:
        print("error:", line)
    count = sum(1 for _ in OUT.rglob("*.py"))
    print(
        f"{count} snippets in {OUT.relative_to(ROOT)}/"
        + (f", {len(errors)} errors" if errors else "")
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
