"""core/35 · torch.fx.

torch.fx represents a model as a Graph of Nodes that can be read, edited and
turned back into Python code. It is the data structure underneath the whole
compiler stack: torch.compile and torch.export both hand you FX graphs, so
knowing how to walk and rewrite one is what makes their output usable.

Docs: https://docs.pytorch.org/docs/2.15/fx.html
      https://docs.pytorch.org/docs/2.15/fx.experimental.html
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import operator
import time
from typing import Any

import torch
import torch.fx as fx
from torch import nn
from torch._decomp import get_decompositions
from torch._dynamo.source import ConstantSource
from torch.fx.experimental import symbolic_shapes
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner
from torch.fx.passes.infra.pass_base import PassResult
from torch.fx.passes.infra.pass_manager import PassManager, this_before_that_pass_constraint
from torch.fx.passes.operator_support import create_op_support
from torch.fx.passes.shape_prop import ShapeProp
from torch.fx.passes.split_module import split_module
from torch.fx.subgraph_rewriter import replace_pattern_with_filters

from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/35",
    title="torch.fx",
    summary=(
        "Symbolic tracing into a Graph of Nodes, editing and recompiling that graph, custom "
        "tracers, interpreters and transformers, pattern rewriting, the bundled passes, the "
        "limits of symbolic tracing, and the experimental ATen-level tracer with symbolic shapes."
    ),
    apis=(
        Api("torch.fx.symbolic_trace"),
        Api("torch.fx.GraphModule"),
        Api("torch.fx.GraphModule.code"),
        Api("torch.fx.GraphModule.graph"),
        Api("torch.fx.GraphModule.recompile"),
        Api("torch.fx.GraphModule.print_readable"),
        Api("torch.fx.GraphModule.add_submodule"),
        Api("torch.fx.GraphModule.delete_all_unused_submodules"),
        Api("torch.fx.Graph"),
        Api("torch.fx.Graph.nodes"),
        Api("torch.fx.Graph.print_tabular"),
        Api("torch.fx.Graph.lint"),
        Api("torch.fx.Graph.inserting_after"),
        Api("torch.fx.Graph.call_function"),
        Api("torch.fx.Graph.call_module"),
        Api("torch.fx.Graph.placeholder"),
        Api("torch.fx.Graph.output"),
        Api("torch.fx.Graph.erase_node"),
        Api("torch.fx.Graph.eliminate_dead_code"),
        Api("torch.fx.Graph.find_nodes"),
        Api("torch.fx.Graph.python_code"),
        Api("torch.fx.Node"),
        Api("torch.fx.Node.args"),
        Api("torch.fx.Node.kwargs"),
        Api("torch.fx.Node.all_input_nodes"),
        Api("torch.fx.Node.format_node"),
        Api("torch.fx.Node.replace_all_uses_with"),
        Api("torch.fx.Node.replace_input_with"),
        Api("torch.fx.Proxy"),
        Api("torch.fx.Tracer"),
        Api("torch.fx.Tracer.is_leaf_module"),
        Api("torch.fx.Tracer.trace"),
        Api("torch.fx.wrap"),
        Api("torch.fx.Interpreter"),
        Api("torch.fx.Interpreter.run"),
        Api("torch.fx.Interpreter.run_node"),
        Api("torch.fx.Transformer"),
        Api("torch.fx.Transformer.call_function"),
        Api("torch.fx.Transformer.transform"),
        Api("torch.fx.replace_pattern"),
        Api("torch.fx.subgraph_rewriter.replace_pattern_with_filters"),
        Api("torch.fx.passes.shape_prop.TensorMetadata"),
        Api("torch.fx.passes.operator_support.create_op_support"),
        Api("torch.fx.passes.infra.pass_manager.this_before_that_pass_constraint"),
        Api("torch.fx.experimental.proxy_tensor.make_fx", stability="experimental"),
        Api("torch.fx.experimental.symbolic_shapes.ShapeEnv", stability="experimental"),
        Api("torch.fx.experimental.symbolic_shapes.is_symbolic", stability="experimental"),
        Api("torch.fx.experimental.symbolic_shapes.free_symbols", stability="experimental"),
        Api(
            "torch.fx.experimental.symbolic_shapes.statically_known_true",
            stability="experimental",
        ),
        Api("torch.fx.experimental.symbolic_shapes.guard_int", stability="experimental"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/fx.html",
        "https://docs.pytorch.org/docs/2.15/fx.experimental.html",
        "https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_transformations.html",
    ),
)


def scaled_tanh(x: torch.Tensor, k: float) -> torch.Tensor:
    """A helper with Python logic that symbolic tracing cannot run on a Proxy."""
    if k <= 0:
        raise ValueError("k must be positive")
    return torch.tanh(x) * k


# torch.fx.wrap must be called at module scope, with the function's name: it
# patches this module's global so that a call with a Proxy is recorded as one
# call_function node instead of being executed (which would fail at `if k <= 0`
# only if k were a Proxy, and otherwise trace into the body).
fx.wrap("scaled_tanh")


class Net(nn.Module):
    """Small on purpose, but it produces every kind of fx node."""

    def __init__(self) -> None:
        super().__init__()
        self.l1 = nn.Linear(4, 8)
        self.act = nn.ReLU()
        self.l2 = nn.Linear(8, 2)
        self.scale = nn.Parameter(torch.tensor(2.0))

    # No type hints on forward: symbolic_trace copies them into the generated
    # code, and with `from __future__ import annotations` they are strings that
    # come out mangled (`x : _torch_Tensor_`).
    def forward(self, x):
        h = self.act(self.l1(x))  # call_module, twice
        h = torch.relu(h) + h.clamp(min=0)  # call_function, call_method, call_function
        return self.l2(h) * self.scale  # call_module, get_attr, call_function


class Block(nn.Module):
    """A user-defined submodule, to show what "leaf module" means."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.linear = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.linear(x))


class Stack(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = Block(4)
        self.second = Block(4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return scaled_tanh(self.second(self.first(x)), 2.0)


def _target(target: Any) -> str:
    """A short readable name for a node target."""
    if isinstance(target, str):
        return target
    text = str(target)
    if text.startswith("<"):  # builtins print as "<built-in function add>"
        return getattr(target, "__name__", text)
    return text


def _rows(graph: fx.Graph) -> list[dict[str, Any]]:
    """A graph as plain rows; the same columns print_tabular shows, plus the users."""
    rows = []
    for node in graph.nodes:
        meta = node.meta.get("tensor_meta")
        rows.append(
            {
                "name": node.name,
                "op": node.op,
                "target": _target(node.target),
                "inputs": [arg.name for arg in node.all_input_nodes],
                "args": str(node.args),
                "kwargs": str(node.kwargs),
                "users": [user.name for user in node.users],
                "shape": "×".join(map(str, meta.shape)) if hasattr(meta, "shape") else "",
            }
        )
    return rows


def _calls(graph: fx.Graph) -> list[str]:
    return [_target(node.target) for node in graph.nodes if node.op.startswith("call")]


@demo("symbolic_trace: a module becomes a Graph")
def trace_and_inspect() -> dict[str, Any]:
    """Trace a module and read the result as code, as a table and node by node."""
    torch.manual_seed(0)
    model = Net()
    # Tracing calls forward once with Proxy objects instead of tensors. Every
    # operation on a Proxy adds a Node; no real computation happens.
    gm = fx.symbolic_trace(model)
    x = torch.randn(3, 4)

    table = ""
    if importlib.util.find_spec("tabulate") is not None:
        # print_tabular needs the optional tabulate package and prints to stdout.
        with contextlib.redirect_stdout(io.StringIO()) as out:
            gm.graph.print_tabular()
        table = out.getvalue()
    first_call = next(node for node in gm.graph.nodes if node.op == "call_module")
    return {
        "type": f"{type(gm).__name__}, a subclass of GraphModule: {isinstance(gm, fx.GraphModule)}",
        # The generated forward. It is ordinary Python, regenerated from the graph.
        "code": gm.code.strip(),
        "print_tabular": table or "(install tabulate to enable Graph.print_tabular)",
        "nodes": _rows(gm.graph),
        "opcodes used": sorted({node.op for node in gm.graph.nodes}),
        "format_node of the first call": first_call.format_node(),
        "its args and kwargs": f"{first_call.args} {first_call.kwargs}",
        # A GraphModule is still an nn.Module with the original parameters.
        "parameters": [name for name, _ in gm.named_parameters()],
        "same output as the original": torch.equal(gm(x), model(x)),
    }


@demo("Building a graph by hand")
def build_by_hand(width: int = 4) -> dict[str, Any]:
    """Create a Graph node by node and wrap it in a GraphModule, without tracing anything."""
    torch.manual_seed(0)
    graph = fx.Graph()
    # Each builder method appends one Node and returns it; passing a Node as an
    # argument is what draws the edge.
    x = graph.placeholder("x")
    hidden = graph.call_module("proj", (x,))
    activated = graph.call_function(torch.tanh, (hidden,))
    graph.output(activated)
    graph.lint()

    # A GraphModule needs a root that owns the things the graph refers to: an
    # nn.Module, or a dict from target name to value.
    gm = fx.GraphModule({"proj": nn.Linear(width, width)}, graph)
    # Submodules can also be attached afterwards, then called from new nodes.
    gm.add_submodule("norm", nn.LayerNorm(width))
    output = next(node for node in gm.graph.nodes if node.op == "output")
    with gm.graph.inserting_after(activated):
        normed = gm.graph.call_module("norm", (activated,))
    output.replace_input_with(activated, normed)
    gm.recompile()

    sample = torch.randn(2, width)
    expected = gm.norm(torch.tanh(gm.proj(sample)))
    return {
        # python_code is what recompile() uses: the source of forward and its globals.
        "graph.python_code('self').src": gm.graph.python_code("self").src.strip(),
        # print_readable shows the same as a class, the form torch.export prints.
        "print_readable": gm.print_readable(print_output=False),
        "nodes": _rows(gm.graph),
        "runs and matches": torch.equal(gm(sample), expected),
    }


@demo("Editing a graph: replace, insert, erase")
def edit_graph(activation: str = "gelu") -> dict[str, Any]:
    """Swap every ReLU for another activation, insert a node, remove one, then recompile.

    `activation` is "gelu", "tanh" or "sigmoid".
    """
    torch.manual_seed(0)
    model = Net()
    gm = fx.symbolic_trace(model)
    before = gm.code.strip()
    new_fn = {"gelu": torch.nn.functional.gelu, "tanh": torch.tanh, "sigmoid": torch.sigmoid}[
        activation
    ]

    replaced = 0
    # The same activation shows up in three guises. A robust pass handles each.
    for node in list(gm.graph.nodes):
        is_relu_module = node.op == "call_module" and isinstance(
            gm.get_submodule(node.target), nn.ReLU
        )
        is_relu_function = node.op == "call_function" and node.target is torch.relu
        if is_relu_module or is_relu_function:
            # Create the new node right after the old one, point every user of
            # the old node at it, then remove the old node.
            with gm.graph.inserting_after(node):
                new_node = gm.graph.call_function(new_fn, node.args, node.kwargs)
            node.replace_all_uses_with(new_node)
            gm.graph.erase_node(node)
            replaced += 1

    # Insert: scale the input of the last linear layer.
    last = next(n for n in gm.graph.nodes if n.op == "call_module" and n.target == "l2")
    source = last.args[0]
    with gm.graph.inserting_after(source):
        halved = gm.graph.call_function(operator.mul, (source, 0.5))
    last.replace_input_with(source, halved)

    # Erase: a node nobody uses can go. erase_node refuses nodes that still
    # have users, which protects against cutting the graph in two.
    clamp = next(n for n in gm.graph.nodes if n.op == "call_method" and n.target == "clamp")
    add = next(iter(clamp.users))
    other = next(arg for arg in add.args if arg is not clamp)
    try:
        gm.graph.erase_node(clamp)
        refusal = "erased"
    except RuntimeError as err:
        refusal = f"RuntimeError: {str(err)[:90]}"
    add.replace_all_uses_with(other)
    # add and clamp are now dead; this removes every unused node at once.
    gm.graph.eliminate_dead_code()

    # lint checks the invariants (topological order, valid targets, one output).
    gm.graph.lint()
    # The Python code is generated from the graph; recompile() refreshes it.
    gm.recompile()
    # The ReLU module is no longer called, so it can be dropped from the module.
    gm.delete_all_unused_submodules()

    x = torch.randn(3, 4)
    h = new_fn(model.l1(x))
    expected = model.l2(new_fn(h) * 0.5) * model.scale
    return {
        "activations replaced": replaced,
        "erase_node on a node that is still used": refusal,
        "code before": before,
        "code after": gm.code.strip(),
        "submodules left": [name for name, _ in gm.named_children()],
        "edited module computes what the edit says": torch.allclose(gm(x), expected),
    }


class _LeafBlocks(fx.Tracer):
    """A tracer that treats our Block as one opaque call instead of tracing into it."""

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        return isinstance(m, Block) or super().is_leaf_module(m, module_qualified_name)


@demo("Proxy, custom Tracer and torch.fx.wrap")
def tracers() -> dict[str, Any]:
    """Decide how deep tracing goes: into user modules, and into plain functions."""
    model = Stack()
    default = fx.symbolic_trace(model)
    # The default tracer stops at torch.nn modules and traces through user modules.
    # A custom tracer returns a Graph; pairing it with the root makes a GraphModule.
    graph = _LeafBlocks().trace(model)
    coarse = fx.GraphModule(model, graph)

    seen: dict[str, str] = {}

    def probe(x: torch.Tensor) -> torch.Tensor:
        # During tracing x is a Proxy: operations on it are recorded, and each
        # result is a new Proxy wrapping the Node that was just created.
        y = x.neg() + 1
        seen["type of x"] = type(x).__name__
        seen["y is a Proxy for node"] = y.node.name if isinstance(y, fx.Proxy) else "?"
        seen["y.node.op"] = y.node.op
        return y

    fx.symbolic_trace(probe)
    x = torch.ones(2, 4)
    return {
        "default tracer: calls": _calls(default.graph),
        "Block as a leaf: calls": _calls(coarse.graph),
        # scaled_tanh was registered with torch.fx.wrap, so it stays one node in
        # both graphs although it is a plain Python function with an `if` inside.
        "wrapped helper is one node": "scaled_tanh" in _calls(default.graph),
        "both graphs agree with the module": bool(
            torch.equal(default(x), model(x)) and torch.equal(coarse(x), model(x))
        ),
        "inside a traced function": seen,
    }


class _Recorder(fx.Interpreter):
    """Runs a graph node by node, noting the output shape and time of each node."""

    def __init__(self, module: fx.GraphModule) -> None:
        super().__init__(module)
        self.records: list[dict[str, Any]] = []

    def run_node(self, n: fx.Node) -> Any:
        start = time.perf_counter()
        result = super().run_node(n)
        elapsed = time.perf_counter() - start
        self.records.append(
            {
                "node": n.name,
                "op": n.op,
                "output shape": tuple(result.shape) if isinstance(result, torch.Tensor) else "",
                "microseconds": round(elapsed * 1e6, 1),
            }
        )
        return result


class _SwapRelu(fx.Transformer):
    """Rebuilds a graph, emitting a different function wherever torch.relu was called."""

    def __init__(self, module: fx.GraphModule, new_fn: Any) -> None:
        super().__init__(module)
        self.new_fn = new_fn

    def call_function(self, target: Any, args: tuple, kwargs: dict) -> Any:
        if target is torch.relu:
            target = self.new_fn
        return super().call_function(target, args, kwargs)


@demo("Interpreter and Transformer")
def interpret_and_transform(batch: int = 3) -> dict[str, Any]:
    """Execute a graph with per-node hooks, and rewrite one by re-emitting it."""
    torch.manual_seed(0)
    model = Net()
    gm = fx.symbolic_trace(model)
    x = torch.randn(batch, 4)

    # An Interpreter executes the graph instead of the generated code, so each
    # node can be observed. This is how shape propagation and profilers are built.
    recorder = _Recorder(gm)
    out = recorder.run(x)

    # A Transformer is an Interpreter that runs on Proxies: overriding one of
    # its methods changes what gets written into the new graph.
    swapped = _SwapRelu(gm, torch.sigmoid).transform()
    h = model.act(model.l1(x))
    expected = model.l2(torch.sigmoid(h) + h.clamp(min=0)) * model.scale
    return {
        "per node": recorder.records,
        "interpreter output equals module output": torch.equal(out, model(x)),
        "calls before": _calls(gm.graph),
        "calls after the Transformer": _calls(swapped.graph),
        "transformed module is correct": torch.allclose(swapped(x), expected),
    }


def _relu_plus_clamp(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x) + x.clamp(min=0)


def _double_relu(x: torch.Tensor) -> torch.Tensor:
    return 2 * torch.relu(x)


@demo("Pattern rewriting with replace_pattern")
def rewrite_patterns(only_wide: bool = False) -> dict[str, Any]:
    """Find a subgraph by example and replace it, optionally only where a filter agrees."""
    torch.manual_seed(0)

    class TwoSites(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.narrow = nn.Linear(4, 4)
            self.wide = nn.Linear(4, 16)

        def forward(self, x):
            a = self.narrow(x)
            a = torch.relu(a) + a.clamp(min=0)
            b = self.wide(a)
            return torch.relu(b) + b.clamp(min=0)

    model = TwoSites()
    x = torch.randn(3, 4)
    gm = fx.symbolic_trace(model)
    before = _calls(gm.graph)

    if only_wide:
        # Shapes are not part of a traced graph until a pass records them.
        ShapeProp(gm).propagate(x)

        def is_wide(match: Any, original: fx.Graph, pattern: fx.Graph) -> bool:
            # nodes_map maps pattern nodes to the nodes they matched.
            (placeholder,) = [n for n in match.nodes_map if n.op == "placeholder"]
            return match.nodes_map[placeholder].meta["tensor_meta"].shape[-1] > 8

        matches = replace_pattern_with_filters(
            gm, _relu_plus_clamp, _double_relu, match_filters=[is_wide]
        )
    else:
        # The pattern and the replacement are themselves traced functions. For
        # non-negative values relu(x) + clamp(x, 0) is exactly 2 * relu(x).
        matches = fx.replace_pattern(gm, _relu_plus_clamp, _double_relu)
    return {
        "matches replaced": len(matches),
        "calls before": before,
        "calls after": _calls(gm.graph),
        "code after": gm.code.strip(),
        "result unchanged": torch.allclose(gm(x), model(x)),
    }


@demo("Bundled passes: shapes, splitting, partitioning, pass manager")
def passes_tour(batch: int = 3) -> dict[str, Any]:
    """Run a few of the passes that ship in torch.fx.passes on one traced module."""
    torch.manual_seed(0)
    model = Net()
    x = torch.randn(batch, 4)

    # --- ShapeProp: run once with a real input, store shape and dtype on each node.
    gm = fx.symbolic_trace(model)
    ShapeProp(gm).propagate(x)
    shapes = {
        node.name: f"{tuple(node.meta['tensor_meta'].shape)} {node.meta['tensor_meta'].dtype}"
        for node in gm.graph.nodes
    }
    # Each entry is a TensorMetadata named tuple (shape, dtype, requires_grad, stride, ...).
    metadata_type = type(next(iter(gm.graph.nodes)).meta["tensor_meta"]).__name__

    # --- split_module: cut the graph into submodules by a function of the node.
    # Here everything up to the first activation is part 0, the rest part 1.
    order = {node.name: i for i, node in enumerate(gm.graph.nodes)}
    boundary = order["act"]
    parts = split_module(gm, model, lambda node: 0 if order[node.name] <= boundary else 1)
    split = {name: _calls(child.graph) for name, child in parts.named_children()}

    # --- Partitioning by capability: which nodes could a backend take over?
    # This pretend backend supports function and method calls but no modules.
    support = create_op_support(
        lambda submodules, node: node.op in ("call_function", "call_method")
    )
    partitioner = CapabilityBasedPartitioner(
        fx.symbolic_trace(model), support, allows_single_node_partition=True
    )
    partitions = [sorted(node.name for node in p.nodes) for p in partitioner.propose_partitions()]

    # --- PassManager: order passes by constraints and run them until done.
    log: list[str] = []

    def drop_identity_clamp(module: fx.GraphModule) -> PassResult:
        """relu output is never negative, so a clamp(min=0) after it does nothing."""
        log.append("drop_identity_clamp")
        changed = False
        for node in module.graph.find_nodes(op="call_method", target="clamp"):
            node.replace_all_uses_with(node.args[0])
            module.graph.erase_node(node)
            changed = True
        module.recompile()
        return PassResult(module, changed)

    def lint(module: fx.GraphModule) -> PassResult:
        log.append("lint")
        module.graph.lint()
        return PassResult(module, False)

    manager = PassManager(
        # Listed in the wrong order on purpose: the constraint puts lint last.
        passes=[lint, drop_identity_clamp],
        constraints=[this_before_that_pass_constraint(drop_identity_clamp, lint)],
        steps=1,
    )
    result = manager(fx.symbolic_trace(model))

    # --- Graph drawing needs the optional pydot package (and Graphviz).
    if importlib.util.find_spec("pydot") is None:
        drawing = "skipped: torch.fx.passes.graph_drawer.FxGraphDrawer needs the pydot package"
    else:
        from torch.fx.passes.graph_drawer import FxGraphDrawer

        dot = FxGraphDrawer(gm, "net").get_dot_graph()
        drawing = f"pydot graph with {len(dot.get_nodes())} nodes"
    return {
        "ShapeProp": shapes,
        "type of node.meta['tensor_meta']": metadata_type,
        "split_module": split,
        "split result equals original": torch.equal(parts(x), model(x)),
        "partitions a function-only backend could take": partitions,
        "PassManager ran": log,
        "graph changed": result.modified,
        "calls after the passes": _calls(result.graph_module.graph),
        "still correct": torch.allclose(result.graph_module(x), model(x)),
        "graph_drawer": drawing,
    }


@demo("Limits of symbolic tracing")
def tracing_limits() -> list[dict[str, str]]:
    """What a Proxy cannot do, with the real errors, and the usual ways around them."""

    class BranchOnData(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2 if x.sum() > 0 else x

    class BranchOnFlag(nn.Module):
        def forward(self, x: torch.Tensor, flag: bool = True) -> torch.Tensor:
            return x * 2 if flag else x - 1

    class LoopOverSize(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for i in range(x.shape[0]):
                x = x + i
            return x

    class UsesLen(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.reshape(len(x), -1)

    class LoopOverConstant(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for i in range(3):
                x = x + i
            return x

    def attempt(module: nn.Module, **kwargs: Any) -> str:
        try:
            # Tracing never sees a tensor: whatever needs a real value (a bool
            # for `if`, an int for range) fails right here, not at run time.
            gm = fx.symbolic_trace(module, **kwargs)
        except Exception as err:
            return f"{type(err).__name__}: {str(err)[:150]}"
        return "traced: " + ", ".join(_calls(gm.graph))

    return [
        {
            "case": "if on tensor values",
            "outcome": attempt(BranchOnData()),
            "why / fix": "a Proxy has no value; use torch.where, or torch.export with torch.cond",
        },
        {
            "case": "if on a bool argument",
            "outcome": attempt(BranchOnFlag()),
            "why / fix": "every argument is a Proxy by default",
        },
        {
            "case": "... with concrete_args={'flag': False}",
            "outcome": attempt(BranchOnFlag(), concrete_args={"flag": False}),
            "why / fix": "the value is baked in and an assert guards it",
        },
        {
            "case": "range(x.shape[0])",
            "outcome": attempt(LoopOverSize()),
            "why / fix": "sizes are Proxies too: symbolic_trace has no shape information",
        },
        {
            "case": "len(x)",
            "outcome": attempt(UsesLen()),
            "why / fix": "builtins need torch.fx.wrap to be recorded",
        },
        {
            "case": "range(3)",
            "outcome": attempt(LoopOverConstant()),
            "why / fix": "Python-only control flow just runs: the loop is unrolled",
        },
    ]


@demo("make_fx: tracing at the ATen level")
def aten_tracing(decompose: bool = True, mode: str = "real") -> dict[str, Any]:
    """torch.fx.experimental.proxy_tensor.make_fx records what the dispatcher executes.

    Experimental. Unlike symbolic_trace it runs the function on real (or fake)
    tensors, so it sees ATen operators and knows every shape. `mode` is "real",
    "fake" (no data, shapes only) or "symbolic" (sizes become symbols).
    """

    def f(x):
        return torch.nn.functional.silu(x) @ x.T

    x = torch.randn(3, 4)
    # A decomposition table maps an operator to a function built from simpler ones.
    table = get_decompositions([torch.ops.aten.silu]) if decompose else None
    gm = make_fx(f, decomposition_table=table, tracing_mode=mode)(x)
    torch_level = fx.symbolic_trace(f)
    placeholder = next(n for n in gm.graph.nodes if n.op == "placeholder")

    def branch(t: torch.Tensor) -> torch.Tensor:
        return t * 2 if t.sum() > 0 else t

    try:
        make_fx(branch)(torch.ones(2))
        data_branch = "traced"
    except RuntimeError as err:
        data_branch = f"RuntimeError: {str(err)[:140]}"
    return {
        "symbolic_trace sees": _calls(torch_level.graph),
        "make_fx sees": _calls(gm.graph),
        "make_fx code": gm.code.strip(),
        # node.meta["val"] holds a FakeTensor (shape, dtype, device, no data);
        # in symbolic mode its sizes are symbols.
        "node.meta['val'] of the input": str(placeholder.meta["val"]),
        "result equals eager": torch.allclose(gm(x), f(x), atol=1e-6),
        "branch on tensor values": data_branch,
    }


@demo("ShapeEnv: symbols, guards and what is statically known")
def shape_env(a: int = 5, b: int = 7) -> dict[str, Any]:
    """Create two symbolic ints by hand and watch Python operations turn into guards.

    Experimental. A ShapeEnv is the bookkeeper behind every symbolic size: it
    owns the symbols, their example values (hints), their ranges and the guards.
    """
    env = symbolic_shapes.ShapeEnv()

    def symbol(name: str, hint: int) -> torch.SymInt:
        # A "source" says where the value comes from, so guards can name it.
        source = ConstantSource(name)
        return env.create_symintnode(
            env.create_symbol(hint, source=source), hint=hint, source=source
        )

    sa, sb = symbol("a", a), symbol("b", b)
    steps = []

    def note(what: str, value: Any) -> None:
        steps.append(
            {
                "operation": what,
                "result": str(value),
                "guards so far": [str(g.expr) for g in env.guards],
            }
        )

    expr = sa * 2 + sb
    note("sa * 2 + sb", expr)
    free = sorted(str(s) for s in symbolic_shapes.free_symbols(expr))
    # Asking a question that needs no assumption adds no guard...
    note("statically_known_true(sa + sb > sa)", symbolic_shapes.statically_known_true(sa + sb > sa))
    # ...and one whose answer depends on the values is reported as "not known".
    note("statically_known_true(sa > 3)", symbolic_shapes.statically_known_true(sa > 3))
    # bool() on a SymBool must return something: it uses the hints and records
    # the answer as a guard, the condition under which this trace stays valid.
    note("bool(sa + sb > 10)", bool(sa + sb > 10))
    # Converting to int specializes the symbol to its hint for good.
    note("guard_int(sa)", symbolic_shapes.guard_int(sa))
    return {
        "type": type(sa).__name__,
        "is_symbolic(sa), is_symbolic(5)": (
            symbolic_shapes.is_symbolic(sa),
            symbolic_shapes.is_symbolic(5),
        ),
        "free_symbols(sa * 2 + sb)": free,
        "steps": steps,
        "ranges at the end": {str(k): str(v) for k, v in env.var_to_range.items()},
    }


@demo("One data structure, three producers")
def fx_family() -> list[dict[str, Any]]:
    """symbolic_trace, torch.compile and torch.export all produce FX GraphModules."""
    torch.manual_seed(0)
    model = Net()
    x = torch.randn(3, 4)
    captured: list[fx.GraphModule] = []

    def backend(gm: fx.GraphModule, example_inputs: list[torch.Tensor]) -> Any:
        # A torch.compile backend receives the graph Dynamo captured; keeping
        # it and returning its forward runs it unchanged (see core/32).
        captured.append(gm)
        return gm.forward

    try:
        torch.compile(model, backend=backend)(x)
    finally:
        torch.compiler.reset()
    exported = torch.export.export(model, (x,))
    traced = fx.symbolic_trace(model)

    def describe(name: str, gm: fx.GraphModule, note: str) -> dict[str, Any]:
        ops = sorted({node.op for node in gm.graph.nodes})
        return {
            "producer": name,
            "is a GraphModule": isinstance(gm, fx.GraphModule),
            "opcodes": ", ".join(ops),
            "calls": ", ".join(_calls(gm.graph)),
            "note": note,
        }

    return [
        describe(
            "fx.symbolic_trace",
            traced,
            "torch-level calls, modules kept as call_module, no shapes",
        ),
        describe(
            "torch.compile (graph given to the backend)",
            captured[0],
            "torch-level calls, parameters lifted to inputs, guarded by Dynamo",
        ),
        describe(
            "torch.export (ep.graph_module)",
            exported.graph_module,
            "ATen operators only, parameters lifted to inputs, shapes in node.meta",
        ),
    ]
