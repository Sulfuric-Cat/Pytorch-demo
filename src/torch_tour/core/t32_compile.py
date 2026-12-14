"""core/32 · torch.compile.

torch.compile turns Python functions into graphs at run time, hands each graph to
a backend, and protects the result with guards so it is only reused when its
assumptions still hold. Most surprises (slow first calls, silent recompiles, parts
that stay in Python) come from those three steps, so this topic makes each of them
visible, mostly with backends that need no C++ compiler.

Docs: https://docs.pytorch.org/docs/2.15/generated/torch.compile.html
      https://docs.pytorch.org/docs/2.15/torch.compiler_api.html
      https://docs.pytorch.org/docs/2.15/logging.html
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import tempfile
import time
import warnings
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch._dynamo
import torch._inductor
from torch import nn
from torch._dynamo.backends.common import aot_autograd
from torch._functorch.aot_autograd import make_boxed_func

from torch_tour.env import Unavailable, pick_device, require
from torch_tour.registry import Api, Topic, demo

_GUIDE = "https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler"

TOPIC = Topic(
    id="core/32",
    title="torch.compile",
    summary=(
        "What torch.compile captures, how guards decide between reuse and recompilation, "
        "where graphs break and how to fix that, the torch.compiler control functions, "
        "and what the inductor backend gains when a C++ compiler is present."
    ),
    apis=(
        Api("torch.compile"),
        Api("torch.compiler.compile"),
        Api("torch.compiler.reset"),
        Api("torch.compiler.list_backends"),
        Api("torch.compiler.get_default_backend"),
        Api("torch.compiler.set_default_backend"),
        Api("torch.compiler.set_stance"),
        Api("torch.compiler.disable"),
        Api("torch.compiler.is_compiling"),
        Api("torch.compiler.is_dynamo_compiling"),
        Api("torch.compiler.is_exporting"),
        Api("torch.compiler.allow_in_graph"),
        Api("torch.compiler.nonstrict_trace"),
        Api("torch.compiler.substitute_in_graph"),
        Api("torch.compiler.assume_constant_result"),
        Api("torch.compiler.nested_compile_region"),
        Api("torch.compiler.wrap_numpy"),
        Api("torch.compiler.skip_guard_on_inbuilt_nn_modules_unsafe"),
        Api("torch.compiler.skip_guard_on_all_nn_modules_unsafe"),
        Api("torch.compiler.skip_guard_on_globals_unsafe"),
        Api("torch.compiler.keep_tensor_guards_unsafe"),
        Api("torch.compiler.keep_portable_guards_unsafe"),
        Api("torch.compiler.skip_all_guards_unsafe"),
        Api("torch.compiler.save_cache_artifacts"),
        Api("torch.compiler.load_cache_artifacts"),
        Api("torch.compiler.load_compiled_function", stability="experimental"),
        Api("torch.compiler.cudagraph_mark_step_begin"),
        Api("torch.compiler.config.recompile_limit"),
        Api("torch.compiler.precompile.capture", stability="prototype"),
        Api("torch.compiler.precompile.load", stability="prototype"),
        Api("torch.compiler.precompile.PrecompiledRunnable", stability="prototype"),
        Api("torch.compiler.PrecompileError", stability="prototype"),
        Api("torch.nn.Module.compile"),
        Api("torch._logging.set_logs", stability="beta"),
        Api("torch._dynamo.explain", url=f"{_GUIDE}/torch.compiler_troubleshooting.html"),
        Api("torch._dynamo.mark_dynamic", url=f"{_GUIDE}/torch.compiler_dynamic_shapes.html"),
        Api(
            "torch._dynamo.maybe_mark_dynamic",
            url=f"{_GUIDE}/torch.compiler_dynamic_shapes.html",
        ),
        Api(
            "torch._inductor.list_mode_options",
            url="https://docs.pytorch.org/docs/2.15/generated/torch.compile.html",
        ),
    ),
    docs=(
        f"{_GUIDE}/torch.compiler.html",
        f"{_GUIDE}/compile/programming_model.html",
        f"{_GUIDE}/compile/programming_model.recompilation.html",
        f"{_GUIDE}/torch.compiler_dynamic_shapes.html",
        f"{_GUIDE}/torch.compiler_fine_grain_apis.html",
        f"{_GUIDE}/torch.compiler_custom_backends.html",
        f"{_GUIDE}/torch.compiler_aot_compile.html",
        f"{_GUIDE}/torch.compiler.config.html",
    ),
)

# A module-level constant that compiled code reads, used to show guards on globals.
SCALE = 2.0

# Every torch log line starts with a level letter, a timestamp, the process id and
# the emitting file. Stripping that prefix leaves the part worth reading.
_LOG_PREFIX = re.compile(r"^[VIWE]\d{4} [\d:.]+ \d+ \S+\] (\[\d+/\d+(_\d+)?\] )?(\[\w+\] ?)?")


def _target(target: Any) -> str:
    """A short readable name for an fx node target."""
    if isinstance(target, str):
        return target
    text = str(target)
    if text.startswith("<"):  # builtins print as "<built-in function add>"
        return getattr(target, "__name__", text)
    return text


def _rows(gm: torch.fx.GraphModule) -> list[dict[str, Any]]:
    """An fx graph as plain rows: one dict per node."""
    return [
        {
            "name": node.name,
            "op": node.op,
            "target": _target(node.target),
            "inputs": [arg.name for arg in node.all_input_nodes],
        }
        for node in gm.graph.nodes
    ]


def _recorder() -> tuple[list[torch.fx.GraphModule], Any]:
    """A backend that keeps every graph it is given and runs it unchanged.

    A backend is any callable `(GraphModule, example_inputs) -> callable`.
    Returning `gm.forward` means "run the captured graph as ordinary Python",
    which is exactly what backend="eager" does, so the number of graphs
    collected is the number of compilations.
    """
    graphs: list[torch.fx.GraphModule] = []

    def backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
        graphs.append(gm)
        return gm.forward

    return graphs, backend


def _clean_log(text: str, limit: int = 60) -> str:
    lines = [_LOG_PREFIX.sub("", line) for line in text.splitlines()]
    if len(lines) > limit:
        lines = [*lines[:limit], f"... ({len(lines) - limit} more lines)"]
    return "\n".join(lines)


def _first_lines(err: BaseException, lines: int = 6, width: int = 200, sep: str = "\n") -> str:
    """The start of a real error message, short enough to read in a table."""
    kept = [line[:width] for line in str(err).strip().splitlines() if line.strip()][:lines]
    return f"{type(err).__name__}: " + sep.join(kept)


def _numeric(x: torch.Tensor) -> torch.Tensor:
    """A chain of pointwise operations: the kind of code where fusing helps most."""
    y = torch.sin(x) ** 2 + torch.cos(x) ** 2
    for _ in range(4):
        y = torch.tanh(y * 1.01 + 0.1) - torch.sigmoid(x)
    return y


def _mlp(width: int = 256) -> nn.Module:
    return nn.Sequential(
        nn.Linear(width, 2 * width),
        nn.GELU(),
        nn.Linear(2 * width, 2 * width),
        nn.GELU(),
        nn.Linear(2 * width, 10),
    ).eval()


def _best_ms(fn: Any, args: tuple, repeats: int) -> float:
    """Best of `repeats` wall-clock times in milliseconds.

    The minimum is less sensitive than the mean to other work on a shared machine.
    """
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - start)
    return best * 1e3


@demo("What torch.compile captures")
def captured_graph(n: int = 4, scale: float = 2.0) -> dict[str, Any]:
    """Record the graph Dynamo traces and the ATen graph AOTAutograd lowers it to.

    Both recorders are custom backends, so no C++ compiler is involved: the
    captured graphs are run as plain Python.
    """

    def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        a = torch.sin(x) + y
        return a.relu() * scale

    x, y = torch.linspace(-1, 1, n), torch.ones(n)
    aten_graphs: list[torch.fx.GraphModule] = []

    def aten_recorder(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
        aten_graphs.append(gm)
        # AOTAutograd calls its compiled functions with one list of arguments
        # ("boxed") so it can free inputs early; make_boxed_func adapts gm.forward.
        return make_boxed_func(gm.forward)

    try:
        dynamo_graphs, recorder = _recorder()
        out_recorded = torch.compile(f, backend=recorder)(x, y)
        # aot_autograd() wraps a compiler so that it receives the graph after
        # functionalization and lowering to ATen operators (what inductor sees).
        out_aten = torch.compile(f, backend=aot_autograd(fw_compiler=aten_recorder))(x, y)
        out_eager_backend = torch.compile(f, backend="eager")(x, y)
        out_aot_eager = torch.compile(f, backend="aot_eager")(x, y)
    finally:
        # Compiled code is cached on the function's code object for the whole
        # process. Resetting keeps this demo from affecting the next one.
        torch.compiler.reset()

    expected = f(x, y)
    return {
        "dynamo code": dynamo_graphs[0].code.strip(),
        "dynamo nodes": _rows(dynamo_graphs[0]),
        "aten code": aten_graphs[0].code.strip(),
        "aten nodes": _rows(aten_graphs[0]),
        # The Python closure variable `scale` was burned into the graph as a constant.
        "constant in graph": dynamo_graphs[0].code.count(str(scale)) == 1,
        "outputs equal eager": {
            "recording backend": torch.allclose(out_recorded, expected),
            "aot_autograd recorder": torch.allclose(out_aten, expected),
            'backend="eager"': torch.allclose(out_eager_backend, expected),
            'backend="aot_eager"': torch.allclose(out_aot_eager, expected),
        },
    }


@demo("Guards: what makes a compiled function recompile")
def recompilation_log(dynamic: str = "None") -> list[dict[str, Any]]:
    """Call one compiled function with changing inputs and count compilations.

    `dynamic` is "None" (specialize first, generalize on the first change),
    "True" (symbolic sizes from the start) or "False" (always specialize).
    """
    graphs, backend = _recorder()
    mode = {"None": None, "True": True, "False": False}[dynamic]

    def f(x: torch.Tensor, c: Any) -> torch.Tensor:
        return x * c + x.shape[0]

    compiled = torch.compile(f, backend=backend, dynamic=mode)
    f32, f64 = torch.float32, torch.float64
    calls = [
        ("first call: float32, size 3, c=2", torch.ones(3, dtype=f32), 2),
        ("same again", torch.ones(3, dtype=f32), 2),
        ("size 4", torch.ones(4, dtype=f32), 2),
        ("size 5", torch.ones(5, dtype=f32), 2),
        ("dtype float64", torch.ones(5, dtype=f64), 2),
        ("Python int c=3", torch.ones(5, dtype=f64), 3),
        ("Python int c=4", torch.ones(5, dtype=f64), 4),
        ("c as a tensor(5)", torch.ones(5, dtype=f64), torch.tensor(5)),
        ("c as a tensor(6)", torch.ones(5, dtype=f64), torch.tensor(6)),
    ]
    rows = []
    try:
        for label, x, c in calls:
            before = len(graphs)
            out = compiled(x, c)
            rows.append(
                {
                    "call": label,
                    "compiled now": len(graphs) > before,
                    "compilations so far": len(graphs),
                    # A symbolic input shows up as an extra SymInt placeholder.
                    "symbolic inputs of newest graph": sum(
                        "Sym" in str(node.type)
                        for node in graphs[-1].graph.nodes
                        if node.op == "placeholder"
                    ),
                    "result correct": torch.equal(out, f(x, c)),
                }
            )
    finally:
        torch.compiler.reset()
    return rows


@demo("Avoiding recompiles on changing sizes")
def dynamic_shape_strategies(first: int = 10, calls: int = 4) -> dict[str, Any]:
    """Count compilations for a run of growing input sizes under each strategy."""
    sizes = [first * (i + 1) for i in range(calls)]

    def f(x: torch.Tensor) -> torch.Tensor:
        return x * x.shape[0]

    def run(dynamic: bool | None = None, mark: Any = None, stance: str = "default") -> int:
        graphs, backend = _recorder()
        compiled = torch.compile(f, backend=backend, dynamic=dynamic)
        try:
            with torch.compiler.set_stance(stance):
                for i, size in enumerate(sizes):
                    x = torch.ones(size)
                    if mark is not None and i == 0:
                        # Marking is read at trace time, so it must be on the
                        # tensor before the first compiled call, never inside f.
                        mark(x, 0)
                    compiled(x)
        finally:
            torch.compiler.reset()
        return len(graphs)

    def run_with_sources() -> int:
        graphs, backend = _recorder()
        compiled = torch.compile(f, backend=backend)
        try:
            # Names an input by its "source": L['x'] is the local variable x.
            with torch.compiler.config.patch(dynamic_sources="L['x']"):
                compiled(torch.ones(sizes[0]))
            for size in sizes[1:]:
                compiled(torch.ones(size))
        finally:
            torch.compiler.reset()
        return len(graphs)

    counts = {
        "dynamic=False": run(dynamic=False),
        "dynamic=None (default)": run(),
        "dynamic=True": run(dynamic=True),
        "mark_dynamic(x, 0)": run(mark=torch._dynamo.mark_dynamic),
        "maybe_mark_dynamic(x, 0)": run(mark=torch._dynamo.maybe_mark_dynamic),
        "config dynamic_sources": run_with_sources(),
        'stance "eager_then_compile"': run(stance="eager_then_compile"),
    }

    # mark_dynamic is a promise. Code that branches on the exact size breaks it,
    # and the compiler reports that instead of silently specializing.
    def specializes(x: torch.Tensor) -> torch.Tensor:
        return x + 1 if x.shape[0] == first else x - 1

    x = torch.ones(first)
    torch._dynamo.mark_dynamic(x, 0)
    try:
        # The failure is also logged at error level; keep stderr quiet.
        with contextlib.redirect_stderr(io.StringIO()):
            torch.compile(specializes, backend="eager")(x)
        violated = "no error"
    except Exception as err:
        violated = _first_lines(err, lines=2, width=260)
    finally:
        torch.compiler.reset()
    return {"sizes": sizes, "compilations": counts, "mark_dynamic on specializing code": violated}


@demo("The recompile limit")
def recompile_limit(limit: int = 3, calls: int = 7) -> dict[str, Any]:
    """With dynamic=False every new size compiles again, until the limit is hit."""
    graphs, backend = _recorder()

    def f(x: torch.Tensor) -> torch.Tensor:
        return x * x.shape[0]

    # The per-call argument overrides the global torch.compiler.config.recompile_limit.
    compiled = torch.compile(f, backend=backend, dynamic=False, recompile_limit=limit)
    log = io.StringIO()
    rows = []
    try:
        # Hitting the limit is reported through the torch logger on stderr.
        with contextlib.redirect_stderr(log):
            for size in range(2, 2 + calls):
                out = compiled(torch.ones(size))
                rows.append(
                    {
                        "input size": size,
                        "compilations so far": len(graphs),
                        "result correct": bool(out[0] == size),
                    }
                )
    finally:
        torch.compiler.reset()
    return {
        "calls": rows,
        "global default limit": torch.compiler.config.recompile_limit,
        # After the limit the function runs as ordinary Python: correct, not compiled.
        "warning": _clean_log(log.getvalue(), limit=4),
    }


@demo("Compiler stances")
def stances() -> list[dict[str, Any]]:
    """torch.compiler.set_stance changes what compiled functions do, without editing them."""
    rows = []

    def trial(stance: str, sizes: list[int], warm: bool) -> None:
        graphs, backend = _recorder()

        @torch.compile(backend=backend)
        def f(x: torch.Tensor) -> torch.Tensor:
            return x.sin() + 1

        outcome = "ran"
        try:
            if warm:
                f(torch.ones(3))  # compile once for size 3 under the default stance
            warm_count = len(graphs)
            with torch.compiler.set_stance(stance):
                for size in sizes:
                    f(torch.ones(size))
        except RuntimeError as err:
            outcome = _first_lines(err, lines=1).split(" filename")[0]
        finally:
            torch.compiler.reset()
        rows.append(
            {
                "stance": stance,
                "compiled before": warm_count,
                "then called with sizes": str(sizes),
                "new compilations": len(graphs) - warm_count,
                "outcome": outcome,
            }
        )

    trial("default", [3, 4], warm=True)
    # Ignore torch.compile entirely: useful to rule the compiler out when debugging.
    trial("force_eager", [3, 4], warm=True)
    # Reuse what exists, never compile more: bounds latency in a serving process.
    trial("eager_on_recompile", [3, 4], warm=True)
    # Turn an unexpected recompile into an error, for tests.
    trial("fail_on_recompile", [3, 4], warm=True)
    # Run the first call eagerly, so the first compile already knows what varies.
    trial("eager_then_compile", [3, 4, 5, 6], warm=False)
    return rows


@demo("Graph breaks and how to remove them")
def graph_breaks() -> dict[str, Any]:
    """Find graph breaks with torch._dynamo.explain, then rewrite the code so none remain."""

    def branch_on_data(x: torch.Tensor) -> torch.Tensor:
        # The branch depends on tensor *values*, which a trace cannot know.
        if x.sum() > 0:
            return x.cos()
        return x.sin()

    def with_cond(x: torch.Tensor) -> torch.Tensor:
        # torch.cond puts both branches into the graph (see core/34).
        return torch.cond(x.sum() > 0, lambda t: t.cos(), lambda t: t.sin(), (x,))

    def with_where(x: torch.Tensor) -> torch.Tensor:
        # Computing both sides and selecting is the simplest fix when both are cheap.
        return torch.where(x.sum() > 0, x.cos(), x.sin())

    def python_side_effect(x: torch.Tensor) -> torch.Tensor:
        y = torch.sin(x)
        os.getpid()  # an opaque C call in the middle of tensor code
        return torch.cos(y)

    def side_effect_moved(x: torch.Tensor) -> torch.Tensor:
        os.getpid()
        return torch.cos(torch.sin(x))

    x = torch.linspace(-1, 2, 6)
    rows = []
    cases = (branch_on_data, with_cond, with_where, python_side_effect, side_effect_moved)
    try:
        for fn in cases:
            # explain() compiles with a recording backend and reports what happened.
            # Dynamo also warns once about the untraceable call; the table says the same.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                report = torch._dynamo.explain(fn)(x)
            reasons = [str(r.reason).strip().splitlines()[0] for r in report.break_reasons]
            rows.append(
                {
                    "function": fn.__name__,
                    "graphs": report.graph_count,
                    "graph breaks": report.graph_break_count,
                    "ops captured": report.op_count,
                    "first break reason": reasons[0] if reasons else "",
                }
            )
            torch.compiler.reset()
        # fullgraph=True turns a graph break into an error with advice.
        try:
            torch.compile(branch_on_data, backend="eager", fullgraph=True)(x)
            error = "no error"
        except Exception as err:
            error = _first_lines(err, lines=3)
    finally:
        torch.compiler.reset()
    return {"explain": rows, "fullgraph=True error": error}


@demo("Backends, modes and where am I running")
def backends_and_flags() -> dict[str, Any]:
    """The registered backends, the default one, the mode presets and the is_* flags."""
    seen: dict[str, tuple[bool, bool, bool]] = {}

    class Probe(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # These flags are read while tracing, so a branch on them is free at
            # run time: only the taken side ends up in the graph.
            flags = (
                torch.compiler.is_compiling(),
                torch.compiler.is_dynamo_compiling(),
                torch.compiler.is_exporting(),
            )
            seen[self.label] = flags
            return x + 1

    def flags_under(label: str, run: Any) -> None:
        probe = Probe()
        probe.label = label
        run(probe)

    x = torch.zeros(2)
    saved = torch.compiler.get_default_backend()
    try:
        flags_under("plain call", lambda m: m(x))
        flags_under("torch.compile", lambda m: torch.compile(m, backend="eager")(x))
        flags_under("torch.export.export", lambda m: torch.export.export(m, (x,)))
        # The default backend is process-wide; a string or a callable is accepted.
        torch.compiler.set_default_backend("eager")
        changed = torch.compiler.get_default_backend()
    finally:
        torch.compiler.set_default_backend(saved)
        torch.compiler.reset()
    return {
        "list_backends()": torch.compiler.list_backends(),
        # Passing None also lists the debugging backends such as eager and aot_eager.
        "list_backends(None), debugging ones": [
            name for name in torch.compiler.list_backends(None) if "eager" in name
        ],
        "default backend": str(saved),
        "after set_default_backend('eager')": str(changed),
        "flags (is_compiling, is_dynamo_compiling, is_exporting)": seen,
        # A mode is a named preset of inductor options; options= sets them one by one.
        "modes": {k: str(v) for k, v in torch._inductor.list_mode_options().items()},
        "number of inductor options": len(torch._inductor.list_options()),
    }


@demo("Controlling what is traced")
def tracing_controls() -> dict[str, Any]:
    """disable, allow_in_graph, nonstrict_trace and assume_constant_result on one helper."""

    def helper(x: torch.Tensor) -> torch.Tensor:
        return x * 2 + 1

    def calls(wrapped: Any) -> list[str]:
        graphs, backend = _recorder()

        def f(x: torch.Tensor) -> torch.Tensor:
            return wrapped(x.sin()).relu()

        try:
            torch.compile(f, backend=backend)(torch.ones(3))
        finally:
            torch.compiler.reset()
        return [
            " → ".join(row["target"] for row in _rows(g) if row["op"].startswith("call"))
            for g in graphs
        ]

    def opaque(x: torch.Tensor) -> torch.Tensor:
        return x * 2 + 1

    # allow_in_graph: Dynamo does not look inside; the call becomes one graph
    # node. AOTAutograd still traces through it, so it must be pure tensor code.
    torch.compiler.allow_in_graph(opaque)

    # nonstrict_trace is the newer form of the same idea, with support for
    # pytree inputs and nn.Module arguments.
    @torch.compiler.nonstrict_trace
    def leaf(x: torch.Tensor) -> torch.Tensor:
        return x * 2 + 1

    # disable: the function always runs as ordinary Python, splitting the graph in two.
    @torch.compiler.disable
    def python_only(x: torch.Tensor) -> torch.Tensor:
        return x * 2 + 1

    # assume_constant_result: the call is evaluated once at trace time and its
    # value is baked in. Nothing checks that it stays constant.
    state = {"k": 3}

    @torch.compiler.assume_constant_result
    def read_k() -> int:
        return state["k"]

    def uses_k(x: torch.Tensor) -> torch.Tensor:
        return x * read_k()

    try:
        compiled = torch.compile(uses_k, backend="eager")
        before = compiled(torch.ones(2)).tolist()
        state["k"] = 5
        stale = compiled(torch.ones(2)).tolist()
    finally:
        torch.compiler.reset()

    return {
        "ops in each captured graph": {
            "plain helper (inlined)": calls(helper),
            "allow_in_graph": calls(opaque),
            "nonstrict_trace": calls(leaf),
            "disable (two graphs)": calls(python_only),
        },
        "assume_constant_result: k=3": before,
        "after k=5, compiled (stale)": stale,
        "after k=5, eager": uses_k(torch.ones(2)).tolist(),
    }


def _adler32_polyfill(data: bytes, value: int = 1, /) -> int:
    """zlib.adler32 in pure Python, for Dynamo to trace instead of the C function."""
    a, b = value & 0xFFFF, (value >> 16) & 0xFFFF
    for byte in data:
        a = (a + byte) % 65521
        b = (b + a) % 65521
    return (b << 16) | a


@demo("Teaching the compiler new functions: substitute_in_graph and wrap_numpy")
def polyfills_and_numpy(n: int = 6) -> dict[str, Any]:
    """Give Dynamo a Python stand-in for a C function, and compile a NumPy function."""
    try:
        # A polyfill is used only while tracing; ordinary calls still reach the C
        # function. Registration is permanent for the process and a second one
        # raises ValueError, which happens when a notebook cell is run again.
        torch.compiler.substitute_in_graph(zlib.adler32, can_constant_fold_through=True)(
            _adler32_polyfill
        )
        registered = "registered now"
    except ValueError:
        registered = "already registered in this process"

    def uses_c_function(x: torch.Tensor) -> torch.Tensor:
        return x + zlib.adler32(b"abc") % 7

    @torch.compiler.wrap_numpy
    def sum_of_squares(a: np.ndarray) -> np.ndarray:
        return np.sum(a * a)

    graphs, backend = _recorder()
    x = torch.arange(n, dtype=torch.float32, requires_grad=True)
    try:
        # fullgraph=True proves there is no graph break left.
        out = torch.compile(uses_c_function, backend=backend, fullgraph=True)(torch.ones(2))
        # Under torch.compile the NumPy calls are traced as tensor operations,
        # which is what makes them differentiable and able to run on a GPU.
        total = torch.compile(sum_of_squares, backend="aot_eager", fullgraph=True)(x)
        total.backward()
        try:
            sum_of_squares(x)
            eager = "ran"
        except RuntimeError as err:
            eager = _first_lines(err, lines=1)
    finally:
        torch.compiler.reset()
    return {
        "polyfill": registered,
        "polyfill agrees with zlib": _adler32_polyfill(b"abc") == zlib.adler32(b"abc"),
        "compiled x + adler32(b'abc') % 7": out.tolist(),
        # The checksum was computed while tracing and folded into a constant.
        "graph code": graphs[0].code.strip(),
        "wrap_numpy: sum(a*a)": total.item(),
        "gradient through NumPy code": x.grad.tolist(),
        "wrap_numpy without torch.compile": eager,
    }


class _Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.linear = nn.Linear(width, width)

    @torch.compiler.nested_compile_region
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.linear(x))


@demo("nested_compile_region: compile a repeated block once")
def nested_regions(blocks: int = 4, width: int = 8) -> dict[str, Any]:
    """Mark a repeated block so its graph is stamped out instead of traced again."""
    torch.manual_seed(0)
    model = nn.Sequential(*[_Block(width) for _ in range(blocks)])
    x = torch.randn(2, width)
    graphs, backend = _recorder()
    try:
        out = torch.compile(model, backend=backend)(x)
    finally:
        torch.compiler.reset()
    gm = graphs[0]
    invoked = [
        node.args[0].target
        for node in gm.graph.nodes
        if node.op == "call_function" and "invoke_subgraph" in _target(node.target)
    ]
    return {
        "blocks in the model": blocks,
        "graphs compiled": len(graphs),
        # Each reuse is one call of the same subgraph with that block's weights.
        "invoke_subgraph calls": len(invoked),
        "distinct subgraphs they call": sorted(set(invoked)),
        "result equals eager": torch.allclose(out, model(x)),
        "outer graph (calls only)": [
            row["target"] for row in _rows(gm) if row["op"].startswith("call")
        ],
    }


@demo("Guard filters: trading safety for speed")
def guard_filters() -> dict[str, Any]:
    """List the guards of one compiled module and what each *_unsafe filter drops."""
    entries: list[Any] = []

    class Scaled(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(4, 4)
            self.k = 3

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x) * self.k * SCALE

    def keep_everything(guard_entries: list[Any]) -> list[bool]:
        # A guard filter receives one entry per guard and answers keep or drop.
        entries.extend(guard_entries)
        return [True] * len(guard_entries)

    def stale_after_change(filter_fn: Any, change: str) -> dict[str, Any]:
        """Compile, change something the code depends on, and call again."""
        global SCALE
        graphs, backend = _recorder()
        model = Scaled()
        options = {"guard_filter_fn": filter_fn} if filter_fn else None
        compiled = torch.compile(model, backend=backend, options=options)
        x = torch.ones(1, 4)
        try:
            compiled(x)
            if change == "global SCALE":
                SCALE = 10.0
            else:
                model.k = 5
            after = compiled(x)
            return {
                "recompiled": len(graphs) == 2,
                "result still correct": torch.allclose(after, model(x)),
            }
        finally:
            SCALE = 2.0
            torch.compiler.reset()

    try:
        torch.compile(Scaled(), backend="eager", options={"guard_filter_fn": keep_everything})(
            torch.ones(1, 4)
        )
    finally:
        torch.compiler.reset()

    filters = {
        "skip_guard_on_inbuilt_nn_modules_unsafe": (
            torch.compiler.skip_guard_on_inbuilt_nn_modules_unsafe
        ),
        "skip_guard_on_all_nn_modules_unsafe": torch.compiler.skip_guard_on_all_nn_modules_unsafe,
        "skip_guard_on_globals_unsafe": torch.compiler.skip_guard_on_globals_unsafe,
        "keep_tensor_guards_unsafe": torch.compiler.keep_tensor_guards_unsafe,
        "keep_portable_guards_unsafe": torch.compiler.keep_portable_guards_unsafe,
        "skip_all_guards_unsafe": torch.compiler.skip_all_guards_unsafe,
    }
    kept = {}
    for name, fn in filters.items():
        verdicts = fn(entries)
        dropped = sorted(
            {e.guard_type for e, keep in zip(entries, verdicts, strict=True) if not keep}
        )
        kept[name] = {
            "kept": sum(verdicts),
            "of": len(entries),
            "guard types with drops": ", ".join(dropped),
        }
    return {
        "guards": [
            {"type": e.guard_type, "on": e.name or "(global state)", "is_global": e.is_global}
            for e in entries
        ],
        "filters": kept,
        "change a module attribute": {
            "default guards": stale_after_change(None, "attribute"),
            "skip_guard_on_all_nn_modules_unsafe": stale_after_change(
                torch.compiler.skip_guard_on_all_nn_modules_unsafe, "attribute"
            ),
        },
        "change a global": {
            "default guards": stale_after_change(None, "global SCALE"),
            "skip_guard_on_globals_unsafe": stale_after_change(
                torch.compiler.skip_guard_on_globals_unsafe, "global SCALE"
            ),
        },
    }


@demo("Compiling a module: torch.compile(module) versus module.compile()")
def module_or_function() -> dict[str, Any]:
    """The three ways to apply the compiler and what each returns."""
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    x = torch.randn(3, 4)
    try:
        # 1. Wrapping returns a new OptimizedModule that holds the original.
        wrapped = torch.compile(model, backend="eager")
        out_wrapped = wrapped(x)

        # 2. Module.compile() compiles in place: same object, same state_dict keys.
        inplace = nn.Linear(4, 2)
        inplace.load_state_dict(model.state_dict())
        inplace.compile(backend="eager")
        out_inplace = inplace(x)

        # 3. As a decorator on a function. torch.compiler.compile is the same function.
        @torch.compiler.compile(backend="eager")
        def affine(t: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.linear(t, model.weight, model.bias)

        out_function = affine(x)
    finally:
        torch.compiler.reset()
    expected = model(x)
    return {
        "type(torch.compile(model))": type(wrapped).__name__,
        "wrapped._orig_mod is model": wrapped._orig_mod is model,
        # The prefix matters when a checkpoint is saved from the wrapper and
        # loaded into a plain module: save wrapped._orig_mod.state_dict() instead.
        "wrapped.state_dict() keys": list(wrapped.state_dict()),
        "type after model.compile()": type(inplace).__name__,
        "in-place state_dict() keys": list(inplace.state_dict()),
        "all three equal eager": bool(
            torch.allclose(out_wrapped, expected)
            and torch.allclose(out_inplace, expected)
            and torch.allclose(out_function, expected)
        ),
    }


@demo("Seeing inside with torch._logging.set_logs")
def compile_logs(artifact: str = "graph_code") -> dict[str, Any]:
    """Capture one logging artifact while a function compiles twice.

    `artifact` is one of "graph_code", "guards", "recompiles", "graph_breaks",
    "bytecode", "aot_graphs".
    """
    if os.environ.get("TORCH_LOGS"):
        # set_logs() is ignored while the environment variable is set, so the
        # demo could neither enable its artifact nor restore the reader's choice.
        raise Unavailable(
            "TORCH_LOGS is set in the environment, which overrides torch._logging.set_logs.",
            "Unset TORCH_LOGS to run this demo.",
        )

    def f(x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] > 3:
            os.getpid()  # causes a graph break on the second call
        return torch.sin(x) + x.cos()

    captured = io.StringIO()
    try:
        # torch loggers write to sys.stderr; redirecting it collects the text
        # without touching logging handlers. Python warnings go to stderr too,
        # so they are silenced to keep the capture to the log artifact.
        with contextlib.redirect_stderr(captured), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch._logging.set_logs(**{artifact: True})
            # aot_graphs only exist when AOTAutograd runs, hence aot_eager.
            compiled = torch.compile(f, backend="aot_eager")
            compiled(torch.ones(3))
            compiled(torch.ones(4))
    finally:
        # Calling set_logs() with no arguments restores the defaults.
        torch._logging.set_logs()
        torch.compiler.reset()
    text = captured.getvalue()
    return {
        "artifact": artifact,
        "equivalent environment variable": f"TORCH_LOGS={artifact}",
        "lines": len(text.splitlines()),
        "log": _clean_log(text),
    }


@demo("Ahead-of-time compile of one function, saved to a file")
def aot_compile_roundtrip(backend: str = "eager") -> dict[str, Any]:
    """torch.compile(...).aot_compile, save_compiled_function and load_compiled_function.

    Experimental. Unlike the lazy default, everything is compiled up front for the
    example inputs, and the result can be loaded later without tracing again.
    """
    if backend == "inductor":
        require("inductor")

    def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return (x + y).sin()

    example = ((torch.randn(3, 4), torch.randn(3, 4)), {})
    a, b = torch.randn(3, 4), torch.randn(3, 4)
    try:
        # fullgraph=True is required: a saved artifact cannot fall back to Python.
        compiled = torch.compile(f, fullgraph=True, backend=backend).aot_compile(example)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "f.pt"
            compiled.save_compiled_function(str(path))
            size = path.stat().st_size
            with open(path, "rb") as handle:
                loaded = torch.compiler.load_compiled_function(handle)
            same = torch.allclose(loaded(a, b), f(a, b))
            try:
                # The artifact keeps its guards, and there is no compiler behind
                # it to recompile for a new shape.
                loaded(torch.randn(5, 4), torch.randn(5, 4))
                other_shape = "ran"
            except RuntimeError as err:
                other_shape = _first_lines(err, lines=3, width=120, sep=" ")
    finally:
        torch.compiler.reset()
    return {
        "type": type(compiled).__name__,
        "file size in bytes": size,
        "loaded result equals eager": same,
        "call with another shape": other_shape,
    }


@demo("torch.compiler.precompile (prototype)")
def precompile_roundtrip(backend: str = "eager") -> dict[str, Any]:
    """Capture fn(model, x) ahead of time into a Python source file plus a cache.

    Prototype API. With backend="eager" the artifact holds the ATen graph and
    needs no C++ compiler; backend="inductor" also stores compiled kernels.
    """
    if backend == "inductor":
        require("inductor")
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    other = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    x = torch.randn(3, 4)
    precompile = torch.compiler.precompile
    try:
        with tempfile.TemporaryDirectory() as folder:
            artifact, cache = str(Path(folder) / "m.py"), str(Path(folder) / "m.cache")
            # The model is an argument, not a closure variable: its weights are
            # lifted to inputs, so the artifact contains no weights.
            with precompile.capture(
                lambda m, t: m(t), artifact_path=artifact, cache_path=cache, backend=backend
            ) as cap:
                captured_out = cap(model, x)
            source = Path(artifact).read_text(encoding="utf-8")
            sizes = {p.name: p.stat().st_size for p in Path(folder).iterdir()}
            # load() executes the artifact, and says so in a warning on stderr.
            with contextlib.redirect_stderr(io.StringIO()) as warning:
                runnable = precompile.load(artifact, cache)
            is_runnable = isinstance(runnable, precompile.PrecompiledRunnable)
            same = torch.allclose(runnable(model, x), model(x))
            same_other = torch.allclose(runnable(other, x), other(x))
            try:
                runnable(model, torch.randn(5, 4))
                other_shape = "ran"
            except torch.compiler.PrecompileError as err:
                other_shape = _first_lines(err, lines=1, width=220)
            runnable.unload()
        try:
            # A capture block that never calls the capture has nothing to write.
            with precompile.capture(
                lambda m, t: m(t), artifact_path="unused.py", cache_path="unused.cache"
            ):
                pass
            empty = "no error"
        except torch.compiler.PrecompileError as err:
            empty = _first_lines(err, lines=1)
    finally:
        torch.compiler.reset()
    return {
        "backend": backend,
        "files written (bytes)": sizes,
        "capture call returned the real result": torch.allclose(captured_out, model(x)),
        "load() returned a PrecompiledRunnable": is_runnable,
        "reloaded equals eager": same,
        "works with other weights of the same structure": same_other,
        "call with another shape": other_shape,
        "empty capture": empty,
        "load warning": _clean_log(warning.getvalue(), limit=2)[:240],
        "artifact head": "\n".join(source.splitlines()[:12]),
    }


@demo(
    "Eager versus inductor",
    slow=True,
    requires=("inductor",),
    fast={"elements": 20_000, "batch": 16, "repeats": 5},
)
def eager_vs_inductor(
    elements: int = 200_000, batch: int = 64, repeats: int = 30, mode: str = "default"
) -> dict[str, Any]:
    """Time a pointwise function and an MLP, eagerly and compiled with inductor.

    The first compiled call is timed separately: it includes tracing, code
    generation and the C++ compiler, and says nothing about steady-state speed.
    """
    device = pick_device()
    torch.manual_seed(0)
    x = torch.randn(elements, device=device)
    model = _mlp().to(device)
    xb = torch.randn(batch, 256, device=device)
    workloads = {"pointwise chain": (_numeric, (x,)), "MLP": (model, (xb,))}
    timings: dict[str, dict[str, float]] = {}
    compile_seconds: dict[str, float] = {}
    equal: dict[str, bool] = {}
    try:
        with torch.no_grad():
            for name, (fn, args) in workloads.items():
                fn(*args)  # warm-up, so one-time allocations are not timed
                eager_ms = _best_ms(fn, args, repeats)
                compiled = torch.compile(fn, mode=mode)
                start = time.perf_counter()
                out = compiled(*args)
                compile_seconds[name] = time.perf_counter() - start
                timings[name] = {"eager": eager_ms, "inductor": _best_ms(compiled, args, repeats)}
                equal[name] = torch.allclose(out, fn(*args), atol=1e-5)
    finally:
        torch.compiler.reset()
    return {
        "device": str(device),
        "mode": mode,
        "milliseconds per call (best of repeats)": timings,
        # Inductor caches generated kernels on disk, so a later run of this demo
        # reports a much shorter first call than the very first run.
        "seconds for the first compiled call": compile_seconds,
        "outputs equal eager": equal,
    }


@demo("The code inductor generates", slow=True, requires=("inductor",))
def generated_code(n: int = 8) -> dict[str, Any]:
    """Capture the output_code artifact: the wrapper and the fused C++ (or Triton) kernel."""
    if os.environ.get("TORCH_LOGS"):
        raise Unavailable(
            "TORCH_LOGS is set in the environment, which overrides torch._logging.set_logs.",
            "Unset TORCH_LOGS to run this demo.",
        )

    def f(x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x) * 2 + 1

    captured = io.StringIO()
    try:
        with contextlib.redirect_stderr(captured):
            torch._logging.set_logs(output_code=True)
            torch.compile(f)(torch.ones(n, device=pick_device()))
    finally:
        torch._logging.set_logs()
        torch.compiler.reset()
    lines = _clean_log(captured.getvalue(), limit=10_000).splitlines()
    # The three pointwise operations become one loop: find the kernel by its name.
    start = next((i for i, line in enumerate(lines) if "fused" in line), 0)
    return {
        "total lines of generated code": len(lines),
        "kernel names": sorted({m for line in lines for m in re.findall(r"\w*fused\w+", line)}),
        "kernel source": "\n".join(lines[start : start + 45]),
    }


@demo("Saving and reloading compile caches", slow=True, requires=("inductor",))
def cache_artifacts(elements: int = 1000) -> dict[str, Any]:
    """save_cache_artifacts / load_cache_artifacts: carry compiled code to another process."""

    def f(x: torch.Tensor) -> torch.Tensor:
        return (torch.sin(x) ** 2 + torch.cos(x) ** 2).sum()

    x = torch.randn(elements, device=pick_device())
    try:
        start = time.perf_counter()
        torch.compile(f)(x)
        first = time.perf_counter() - start
        # Everything the caches collected in this process, as one bytes object.
        saved = torch.compiler.save_cache_artifacts()
        if saved is None:
            raise Unavailable("This build produced no cache artifacts to save.")
        blob, info = saved
        # reset() forgets the in-memory compiled code, as a new process would.
        torch.compiler.reset()
        loaded = torch.compiler.load_cache_artifacts(blob)
        start = time.perf_counter()
        out = torch.compile(f)(x)
        second = time.perf_counter() - start
    finally:
        torch.compiler.reset()
    return {
        "bytes": len(blob),
        "artifact kinds saved": {kind: len(keys) for kind, keys in info.artifacts.items()},
        "artifact kinds loaded": sorted(loaded.artifacts) if loaded else [],
        "seconds, first compile": first,
        "seconds, compile after loading artifacts": second,
        "result correct": bool(torch.allclose(out, f(x))),
    }


@demo("CUDA graphs: marking where a step begins", slow=True, requires=("cuda", "inductor"))
def cudagraph_steps(steps: int = 3) -> dict[str, Any]:
    """mode="reduce-overhead" replays CUDA graphs; outputs of one step are freed by the next.

    The compiler assumes each call of a compiled function starts a new step.
    When one step calls compiled code more than once, that guess is wrong and
    `cudagraph_mark_step_begin` states the boundary explicitly.
    """

    @torch.compile(mode="reduce-overhead")
    def noise() -> torch.Tensor:
        return torch.rand(4, device=pick_device())

    sums = []
    try:
        for _ in range(steps):
            torch.compiler.cudagraph_mark_step_begin()
            # Both results belong to the same step, so both are still alive here.
            sums.append((noise() + noise()).sum().item())
    finally:
        torch.compiler.reset()
    return {"steps": steps, "sum per step": sums}
