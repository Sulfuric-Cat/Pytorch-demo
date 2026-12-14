"""core/34 · Control flow operators and symbolic numbers.

A traced graph is a straight line, so an `if` on tensor values or a size that is
only known at run time has no place in it. torch.cond and its siblings put the
branches themselves into the graph, and SymInt/SymFloat/SymBool stand in for the
numbers a trace cannot know. Together they are what lets torch.export and
torch.compile keep data-dependent programs whole.

Docs: https://docs.pytorch.org/docs/2.15/torch.html#control-flow
      https://docs.pytorch.org/docs/2.15/higher_order_ops/index.html
      https://docs.pytorch.org/docs/2.15/torch.html#symbolic-numbers
"""

from __future__ import annotations

import contextlib
import io
import warnings
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch._higher_order_ops import map as hop_map
from torch._higher_order_ops import scan
from torch._higher_order_ops.associative_scan import associative_scan
from torch._higher_order_ops.switch import switch
from torch.export import Dim
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import guard_or_false

from torch_tour.registry import Api, Topic, demo

_HOP = "https://docs.pytorch.org/docs/2.15/higher_order_ops"
_SYM = "https://docs.pytorch.org/docs/2.15/torch.html#symbolic-numbers"
_DDE = (
    "https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/"
    "dynamic_shapes_troubleshooting_guardon_errors.html"
)

TOPIC = Topic(
    id="core/34",
    title="Control flow operators and symbolic numbers",
    summary=(
        "torch.cond and the other structured control flow operators keep branches and loops "
        "inside a captured graph; symbolic numbers carry sizes and values that are unknown "
        "while tracing, together with the guards and runtime asserts they produce."
    ),
    apis=(
        Api("torch.cond", stability="prototype"),
        Api("torch.while_loop", stability="prototype", url=f"{_HOP}/while_loop.html"),
        Api("torch._higher_order_ops.switch.switch", "prototype", f"{_HOP}/switch.html"),
        Api("torch._higher_order_ops.scan.scan", "prototype", f"{_HOP}/scan.html"),
        Api("torch._higher_order_ops.map.map", "prototype", f"{_HOP}/map.html"),
        Api(
            "torch._higher_order_ops.associative_scan.associative_scan",
            "prototype",
            f"{_HOP}/associative_scan.html",
        ),
        Api("torch.SymInt"),
        Api("torch.SymFloat"),
        Api("torch.SymBool"),
        Api("torch.sym_int", url=_SYM),
        Api("torch.sym_float", url=_SYM),
        Api("torch.sym_max", url=_SYM),
        Api("torch.sym_min", url=_SYM),
        Api("torch.sym_not", url=_SYM),
        Api("torch.sym_ite", url=_SYM),
        Api("torch.sym_sum", url=_SYM),
        Api("torch.sym_sqrt", url=_SYM),
        Api("torch.sym_fresh_size", url=_SYM),
        Api("torch.sym_constrain_range", url=_SYM),
        Api("torch.sym_constrain_range_for_size", url=_SYM),
        Api("torch._check", url=_DDE),
        Api("torch.fx.experimental.symbolic_shapes.guard_or_false", stability="experimental"),
        Api("torch.fx.experimental.proxy_tensor.make_fx", stability="experimental"),
    ),
    docs=(
        f"{_HOP}/index.html",
        f"{_HOP}/cond.html",
        f"{_HOP}/while_loop.html",
        _DDE,
        "https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/"
        "dynamic_shapes_core_concepts.html",
    ),
)


def _quiet() -> contextlib.ExitStack:
    """Silence stdout, stderr and warnings: failed traces print the partial graph."""
    stack = contextlib.ExitStack()
    sink = io.StringIO()
    stack.enter_context(contextlib.redirect_stdout(sink))
    stack.enter_context(contextlib.redirect_stderr(sink))
    stack.enter_context(warnings.catch_warnings())
    warnings.simplefilter("ignore")
    return stack


def _explanation(err: BaseException, width: int = 230) -> str:
    """The informative line of a real error from the tracing stack.

    These errors are wrapped several times. The line that names the violated
    rule starts with "Explanation:" or is quoted inside a RuntimeError(...).
    """
    text = str(err)
    for marker in ('got RuntimeError("', "got RuntimeError('"):
        if marker in text:
            inner = text.split(marker, 1)[1]
            return inner.split('")', 1)[0].split("')", 1)[0].replace("\\n", " ")[:width]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for i, line in enumerate(lines):
        if line.startswith("Explanation:"):
            # The first line names the problem, the Explanation says what the rule is.
            return f"{lines[i - 1]}. {line.removeprefix('Explanation: ')}"[:width]
    if lines and lines[0].endswith(":") and len(lines) > 1:
        return f"{lines[0]} {lines[1]}"[:width]
    return lines[0][:width] if lines else type(err).__name__


def _outcome(fn: Callable[[], Any]) -> str:
    try:
        with _quiet():
            result = fn()
    except Exception as err:
        return f"{type(err).__name__}: {_explanation(err)}"
    if isinstance(result, torch.Tensor):
        return f"ok, tensor of shape {tuple(result.shape)}"
    return f"ok, {result}"


def _cos(t: torch.Tensor) -> torch.Tensor:
    return t.cos()


def _sin(t: torch.Tensor) -> torch.Tensor:
    return t.sin()


@demo("torch.cond in eager mode")
def cond_eager(shift: float = 0.5, n: int = 6) -> dict[str, Any]:
    """Call torch.cond directly: it picks a branch from a tensor predicate."""
    x = torch.linspace(-1, 1, n) + shift
    try:
        out = torch.cond(x.sum() > 0, _cos, _sin, (x,))
        # A Python bool predicate is an ordinary `if`: only one branch is ever
        # looked at, which is also why export would bake that branch in.
        python_pred = torch.cond(n > 4, _cos, _sin, (x,))

        # Gradients flow through whichever branch ran.
        w = x.clone().requires_grad_()
        torch.cond(w.sum() > 0, lambda t: (t**2).sum(), lambda t: t.sum(), (w,)).backward()

        def wrong_dtype() -> torch.Tensor:
            # With a tensor predicate the call is traced, so both branches are
            # checked even though only one runs.
            return torch.cond(x.sum() > -1e9, _cos, lambda t: t.long(), (x,))

        mismatch = _outcome(wrong_dtype)
    finally:
        # An eager cond with a tensor predicate is compiled by Dynamo behind the
        # scenes; resetting drops that cached code again.
        torch.compiler.reset()
    took_true = bool(x.sum() > 0)
    return {
        "x.sum()": x.sum().item(),
        "branch taken": "true_fn (cos)" if took_true else "false_fn (sin)",
        "result matches that branch": torch.equal(out, x.cos() if took_true else x.sin()),
        "Python bool predicate": torch.equal(python_pred, x.cos() if n > 4 else x.sin()),
        "gradient": w.grad.tolist(),
        "gradient is 2x (true branch) or 1 (false branch)": torch.equal(
            w.grad, 2 * x if took_true else torch.ones(n)
        ),
        "branch that never runs returns another dtype": mismatch,
    }


class _DataCond(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cond(x.sum() > 0, lambda t: t.cos() + 1, _sin, (x,))


class _ShapeCond(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cond(x.shape[0] > 4, _cos, _sin, (x,))


@demo("torch.cond inside torch.export")
def cond_exported(predicate: str = "data") -> dict[str, Any]:
    """Export a module that uses cond and look at where the branches went.

    `predicate` is "data" (depends on tensor values), "dynamic shape" (depends
    on a size declared dynamic) or "static shape" (depends on a fixed size).
    """
    x = torch.linspace(-1, 2, 6)
    with _quiet():
        if predicate == "data":
            ep = torch.export.export(_DataCond(), (x,))
        elif predicate == "dynamic shape":
            ep = torch.export.export(_ShapeCond(), (x,), dynamic_shapes={"x": {0: Dim.DYNAMIC}})
        else:
            # With a static shape the predicate is a plain Python bool while
            # tracing, so one branch is baked in and no cond remains.
            ep = torch.export.export(_ShapeCond(), (x,))
    branches = {name: child.code.strip() for name, child in ep.graph_module.named_children()}
    module = ep.module()
    reference = _DataCond() if predicate == "data" else _ShapeCond()
    checks = {}
    for label, sample in (("example input", x), ("negated input", -x)):
        checks[label] = torch.allclose(module(sample), reference(sample))
    if predicate != "data":
        short = torch.ones(3)
        try:
            checks["length 3"] = torch.allclose(module(short), reference(short))
        except Exception as err:
            checks["length 3"] = f"{type(err).__name__}: {str(err).splitlines()[0]}"
    torch.compiler.reset()
    return {
        "top-level graph": ep.graph_module.code.strip(),
        "branch subgraphs": branches,
        "cond operators in the graph": sum(
            node.op == "call_function" and str(node.target) == "cond" for node in ep.graph.nodes
        ),
        "program agrees with eager on": checks,
    }


@demo("Rules for the branch functions")
def cond_rules() -> list[dict[str, str]]:
    """Break each rule in turn and show the error torch.cond raises."""
    x = torch.linspace(-1, 2, 6)
    log: list[int] = []
    scale = torch.tensor(3.0)

    def mutates(t: torch.Tensor) -> torch.Tensor:
        t.add_(1)
        return t.cos()

    def appends(t: torch.Tensor) -> torch.Tensor:
        log.append(1)
        return t.cos()

    cases: list[tuple[str, str, Callable, Callable]] = [
        ("same structure", "tensor vs tuple of two", _cos, lambda t: (t.sin(), t.cos())),
        ("same dtype", "float32 vs int64", _cos, lambda t: t.long()),
        ("tensor or int/bool outputs", "returns a float", lambda t: 1.0, lambda t: 2.0),
        ("no input mutation", "t.add_(1) inside a branch", mutates, _sin),
        ("no side effects", "appends to an outer list", appends, _sin),
        ("no aliasing of inputs", "returns its input", lambda t: t, _sin),
        # Allowed: closures become explicit inputs of the branch subgraphs.
        ("closures are fine", "uses an outer tensor", lambda t: t * scale, _sin),
        # Allowed: shapes may differ; the result then has an unknown size.
        ("shapes may differ", "6 elements vs 2", _cos, lambda t: t[:2].sin()),
    ]
    rows = []
    try:
        for rule, what, true_fn, false_fn in cases:
            # true_fn/false_fn are bound as defaults so each lambda keeps its own pair.
            def call(tf: Callable = true_fn, ff: Callable = false_fn) -> torch.Tensor:
                return torch.cond(x.sum() > 0, tf, ff, (x.clone(),))

            rows.append({"rule": rule, "this case": what, "outcome": _outcome(call)})
    finally:
        torch.compiler.reset()
    return rows


def _count_positive(i: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    return i.sum() > 0


def _halve_count_double_value(
    i: torch.Tensor, value: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return i - 1, value * 2


class _Doubler(nn.Module):
    def forward(self, i: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.while_loop(_count_positive, _halve_count_double_value, (i, value))


@demo("torch.while_loop: a loop whose length depends on data")
def while_loop_demo(iterations: int = 3, exported_iterations: int = 10) -> dict[str, Any]:
    """Double a tensor `iterations` times, where the count is a tensor value.

    torch.while_loop is a prototype. It is documented on the "Control Flow
    Operators" pages of the 2.15 docs, not in the torch reference section that
    lists torch.cond.
    """
    value = torch.ones(3)
    try:
        with _quiet():
            _, eager = torch.while_loop(
                _count_positive, _halve_count_double_value, (torch.tensor([iterations]), value)
            )
            # Exported once with a count of 3, then run with another count: a
            # plain Python loop would have been unrolled three times for good.
            ep = torch.export.export(_Doubler(), (torch.tensor([3]), value))
            _, later = ep.module()(torch.tensor([exported_iterations]), value)

            def grows() -> Any:
                return torch.while_loop(
                    _count_positive,
                    lambda i, v: (i - 1, torch.cat([v, v])),
                    (torch.tensor([2]), value),
                )

            growing = _outcome(grows)
    finally:
        torch.compiler.reset()
    return {
        f"eager, {iterations} iterations": eager.tolist(),
        "subgraphs of the exported program": [name for name, _ in ep.graph_module.named_children()],
        "top-level graph": ep.graph_module.code.strip(),
        f"exported with 3, run with {exported_iterations}": later.tolist(),
        "equals 2 ** iterations": bool((later == 2.0**exported_iterations).all()),
        # Carried values must keep their shape and dtype from one iteration to the next.
        "body that changes a shape": growing,
    }


@demo("switch, scan, map and associative_scan")
def other_operators(n: int = 5) -> dict[str, Any]:
    """The other structured operators of torch._higher_order_ops, run eagerly.

    All are prototypes with their own page under "Control Flow Operators"; unlike
    cond and while_loop they have no alias in the torch namespace in 2.15.
    """
    x = torch.linspace(0, 1, 4)
    xs = torch.arange(1, n + 1, dtype=torch.float32)

    def running_sum(carry: torch.Tensor, item: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        total = carry + item
        # Outputs may not alias each other, hence the clone.
        return total, total.clone()

    class Scan(nn.Module):
        def forward(self, xs: torch.Tensor) -> torch.Tensor:
            return scan(running_sum, init=torch.zeros_like(xs[0]), xs=xs)[1]

    try:
        with _quiet():
            branches = [_cos, _sin, lambda t: t * 0]
            # switch is cond with N branches; an index past the end is clamped.
            picked = [switch(torch.tensor(i), branches, (x,)) for i in range(4)]
            # scan threads a carry through the rows: a loop with a known length
            # that stays one node in the graph instead of being unrolled.
            carry, sums = scan(running_sum, init=torch.zeros(()), xs=xs)
            # map applies a function to every slice along the first dimension.
            mapped = hop_map(lambda row: row.sin() + row.cos(), torch.ones(3, 4))
            # associative_scan may regroup the combine calls (a tree instead of
            # a chain), which is only valid for associative functions.
            products = associative_scan(lambda a, b: a * b, xs, dim=0, combine_mode="generic")
            ep = torch.export.export(Scan(), (xs,), dynamic_shapes={"xs": {0: Dim.DYNAMIC}})
            longer = torch.arange(1, 2 * n + 1, dtype=torch.float32)
            exported = ep.module()(longer)
    finally:
        torch.compiler.reset()
    return {
        "switch: index 0..3 picks": [
            "cos" if torch.equal(p, x.cos()) else "sin" if torch.equal(p, x.sin()) else "zeros"
            for p in picked
        ],
        "scan: running sums": sums.tolist(),
        "scan: final carry": carry.item(),
        "scan equals cumsum": torch.equal(sums, xs.cumsum(0)),
        "map: output shape": tuple(mapped.shape),
        "associative_scan: running products": products.tolist(),
        "associative_scan equals cumprod": torch.equal(products, xs.cumprod(0)),
        "scan nodes in the exported graph": sum(
            node.op == "call_function" and str(node.target) == "scan" for node in ep.graph.nodes
        ),
        "exported scan on twice the length": torch.equal(exported, longer.cumsum(0)),
    }


@demo("Symbolic numbers: SymInt, SymFloat, SymBool")
def symbolic_numbers(rows: int = 3, cols: int = 4) -> list[dict[str, str]]:
    """Trace a function symbolically and record what arithmetic on its sizes produces.

    On plain Python numbers the sym_* helpers behave like their builtins; on
    symbolic numbers they build expressions instead of forcing a value.
    """
    seen: dict[str, Any] = {}

    def f(x: torch.Tensor) -> torch.Tensor:
        n, m = x.shape
        seen["x.shape[0]"] = (n, rows)
        seen["n * 2 + m"] = (n * 2 + m, rows * 2 + cols)
        seen["n > m"] = (n > m, rows > cols)
        seen["torch.sym_not(n > m)"] = (torch.sym_not(n > m), not rows > cols)
        seen["torch.sym_float(n) / 2"] = (torch.sym_float(n) / 2, rows / 2)
        seen["torch.sym_int(torch.sym_float(n) / 2)"] = (
            torch.sym_int(torch.sym_float(n) / 2),
            int(rows / 2),
        )
        # max(n, m) would have to decide n < m now, which specializes the trace.
        seen["torch.sym_max(n, m)"] = (torch.sym_max(n, m), max(rows, cols))
        seen["torch.sym_min(n, m)"] = (torch.sym_min(n, m), min(rows, cols))
        seen["torch.sym_ite(n > 1, n, m)"] = (
            torch.sym_ite(n > 1, n, m),
            rows if rows > 1 else cols,
        )
        seen["torch.sym_sum([n, m, 1])"] = (torch.sym_sum([n, m, 1]), rows + cols + 1)
        seen["torch.sym_sqrt(n)"] = (torch.sym_sqrt(n), rows**0.5)
        return x.reshape(n * m)

    # tracing_mode="symbolic" gives every input size a symbol instead of a number.
    make_fx(f, tracing_mode="symbolic")(torch.zeros(rows, cols))
    table = []
    for label, (symbolic, plain) in seen.items():
        is_symbolic = isinstance(symbolic, torch.SymInt | torch.SymFloat | torch.SymBool)
        table.append(
            {
                "expression": label,
                "type while tracing": type(symbolic).__name__,
                "symbolic value": str(symbolic),
                # Every symbolic number remembers the value it had in the
                # example ("hint"), which is how tracing can still take branches.
                "hint": str(symbolic.node.hint) if is_symbolic else "",
                "same with Python numbers": str(plain),
            }
        )
    return table


@demo("Where symbols appear and how they create guards")
def symbols_and_guards(batch: int = 3) -> dict[str, Any]:
    """Symbols in an exported program, and the guard a branch on a size leaves behind."""

    class Flatten(nn.Module):
        def forward(self, x: torch.Tensor, k: int) -> torch.Tensor:
            return x.reshape(-1)[:k] * x.shape[0]

    x = torch.zeros(batch, 4)
    with _quiet():
        ep = torch.export.export(
            Flatten(),
            (x, 2),
            # A Python int argument can be symbolic too.
            dynamic_shapes={"x": {0: Dim("batch", min=2, max=10)}, "k": Dim.DYNAMIC},
        )
    symbolic_nodes = {
        node.name: f"{type(node.meta['val']).__name__} {node.meta['val']}"
        for node in ep.graph.nodes
        if isinstance(node.meta.get("val"), torch.SymInt | torch.SymFloat | torch.SymBool)
    }

    def branches(t: torch.Tensor) -> torch.Tensor:
        # A Python `if` needs an answer now. The tracer uses the example's size
        # to choose, and records the choice as a guard on the symbol.
        if t.shape[0] > 2:
            return t * 2
        return t

    def branch_free(t: torch.Tensor) -> torch.Tensor:
        return t * torch.sym_ite(t.shape[0] > 2, 2, 1)

    def guards_of(fn: Callable) -> list[str]:
        gm = make_fx(fn, tracing_mode="symbolic")(torch.zeros(batch, 4))
        placeholder = next(n for n in gm.graph.nodes if n.op == "placeholder")
        shape_env = placeholder.meta["val"].shape[0].node.shape_env
        return [str(guard.expr) for guard in shape_env.guards]

    return {
        "input shapes in the exported program": {
            node.name: str(tuple(node.meta["val"].shape))
            for node in ep.graph.nodes
            if node.op == "placeholder" and isinstance(node.meta["val"], torch.Tensor)
        },
        "graph inputs": [type(spec.arg).__name__ for spec in ep.graph_signature.input_specs],
        "nodes that carry a symbolic number": symbolic_nodes,
        "range_constraints": {str(k): str(v) for k, v in ep.range_constraints.items()},
        "guards after `if t.shape[0] > 2`": guards_of(branches),
        "guards with torch.sym_ite instead": guards_of(branch_free),
    }


@demo("Data-dependent errors and torch._check")
def data_dependent(threshold: int = 4) -> dict[str, Any]:
    """A value read from a tensor has no hint, so branching on it cannot be traced.

    The fixes the docs recommend: remove the branch, state a fact with
    torch._check, or choose a default with guard_or_false.
    """

    class Branches(nn.Module):
        def forward(self, x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
            k = n.item()
            if k > threshold:
                return x * 2
            return x + 3

    class Checked(nn.Module):
        def forward(self, x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
            k = n.item()
            # "I know this always holds": the tracer may now assume it, and the
            # exported program asserts it at run time.
            torch._check(k > threshold)
            if k > threshold:
                return x * 2
            return x + 3

    class Defaulted(nn.Module):
        def forward(self, x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
            k = n.item()
            # "If you cannot tell, take the general path": no error, no assert.
            if guard_or_false(k == 0):
                return torch.zeros_like(x)
            return x * k

    x, n = torch.ones(3), torch.tensor(threshold + 1)
    with _quiet():
        try:
            torch.export.export(Branches(), (x, n))
            refused = "exported"
        except Exception as err:
            refused = f"{type(err).__name__}: {str(err).splitlines()[0]}"
        checked = torch.export.export(Checked(), (x, n))
        defaulted = torch.export.export(Defaulted(), (x, n))
    module = checked.module()
    try:
        module(x, torch.tensor(threshold))
        violated = "ran"
    except RuntimeError as err:
        violated = f"RuntimeError: {err}"
    return {
        "if on n.item()": refused,
        "with torch._check: range of u0": {
            str(k): str(v) for k, v in checked.range_constraints.items()
        },
        "with torch._check: operators": [
            str(node.target).removeprefix("aten.")
            for node in checked.graph.nodes
            if node.op == "call_function"
        ],
        "checked program, n above the threshold": module(x, torch.tensor(threshold + 5)).tolist(),
        "checked program, n at the threshold": violated,
        "with guard_or_false: operators": [
            str(node.target).removeprefix("aten.")
            for node in defaulted.graph.nodes
            if node.op == "call_function"
        ],
        "guard_or_false program, n = 4": defaulted.module()(x, torch.tensor(4)).tolist(),
    }


@demo("Constraining an unknown number")
def constrain_ranges(upper: int = 10) -> dict[str, Any]:
    """sym_constrain_range, sym_constrain_range_for_size, torch._check and sym_fresh_size.

    torch._check_is_size also exists, but 2.15 deprecates it with a FutureWarning
    in favor of `torch._check(k >= 0)`, so it is not used here.
    """

    def export_ranges(body: Callable[[Any], None]) -> dict[str, str]:
        class Reads(nn.Module):
            def forward(self, n: torch.Tensor) -> torch.Tensor:
                k = n.item()
                body(k)
                return torch.ones(3) * k

        with _quiet():
            ep = torch.export.export(Reads(), (torch.tensor(5),))
        return {str(k): str(v) for k, v in ep.range_constraints.items()}

    class Fresh(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # A new symbol with the same run-time value but no history: it
            # forgets what the tracer knew about x.shape[0].
            k = torch.sym_fresh_size(x.shape[0])
            return x[:k]

    with _quiet():
        fresh = torch.export.export(Fresh(), (torch.ones(6),), dynamic_shapes=({0: Dim.DYNAMIC},))

    def eager(fn: Callable[[], Any]) -> str:
        try:
            fn()
            return "passes"
        except RuntimeError as err:
            return f"RuntimeError: {str(err).split(' (Could this')[0]}"

    return {
        # On plain ints these are immediate range checks.
        "eager": {
            "sym_constrain_range(5, min=1, max=10)": eager(
                lambda: torch.sym_constrain_range(5, min=1, max=10)
            ),
            "sym_constrain_range(50, min=1, max=10)": eager(
                lambda: torch.sym_constrain_range(50, min=1, max=10)
            ),
            "sym_constrain_range_for_size(-1)": eager(
                lambda: torch.sym_constrain_range_for_size(-1)
            ),
            "_check(False, lambda: 'my message')": eager(
                lambda: torch._check(False, lambda: "my message")
            ),
            "sym_fresh_size(4)": str(torch.sym_fresh_size(4)),
        },
        # While tracing they narrow the range of the symbol, and the range
        # becomes a runtime assert in the exported program.
        "range of k = n.item() in an exported program": {
            "nothing": export_ranges(lambda k: None),
            f"sym_constrain_range(k, min=1, max={upper})": export_ranges(
                lambda k: torch.sym_constrain_range(k, min=1, max=upper)
            ),
            f"sym_constrain_range_for_size(k, max={upper})": export_ranges(
                lambda k: torch.sym_constrain_range_for_size(k, max=upper)
            ),
            "_check(k >= 0)": export_ranges(lambda k: torch._check(k >= 0)),
        },
        # s.. is the declared input size, u.. are symbols without a hint: the
        # fresh one and the length of the slice taken with it.
        "symbols after sym_fresh_size(x.shape[0]) in export": sorted(
            str(k) for k in fresh.range_constraints
        ),
    }
