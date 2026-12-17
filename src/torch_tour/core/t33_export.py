"""core/33 · torch.export.

torch.export traces a module once, ahead of time, into an ExportedProgram: one
flat graph of ATen operators plus a signature that says which inputs are weights.
The result no longer needs the Python class that produced it, which is what makes
it the hand-off format to ExecuTorch, ONNX and AOTInductor, and the replacement
for the deprecated TorchScript.

Docs: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html
      https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/api_reference.html
"""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import time
import warnings
import zipfile
import zlib
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.utils._pytree as pytree
from torch import nn
from torch.export import CustomDecompTable, Dim
from torch.export.exported_program import ModuleCallEntry
from torch.export.graph_signature import (
    ExportGraphSignature,
    InputKind,
    InputSpec,
    OutputKind,
    OutputSpec,
)
from torch.export.pt2_archive import is_pt2_package
from torch.export.unflatten import FlatArgsAdapter
from torch.utils.tensorboard import SummaryWriter

from torch_tour.registry import Api, Topic, demo
from torch_tour.training import Step, grad_norm

_GUIDE = "https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler"

TOPIC = Topic(
    id="core/33",
    title="torch.export",
    summary=(
        "Exporting a module to an ExportedProgram: the graph and its signature, strict and "
        "non-strict tracing, dynamic shapes, decomposition to smaller operator sets, saving, "
        "unflattening, and what to do when export refuses a model."
    ),
    apis=(
        Api("torch.export.export"),
        Api("torch.export.ExportedProgram"),
        Api("torch.export.ExportedProgram.graph_module"),
        Api("torch.export.ExportedProgram.graph"),
        Api("torch.export.ExportedProgram.graph_signature"),
        Api("torch.export.ExportedProgram.state_dict"),
        Api("torch.export.ExportedProgram.range_constraints"),
        Api("torch.export.ExportedProgram.module_call_graph"),
        Api("torch.export.ExportedProgram.call_spec"),
        Api("torch.export.ExportedProgram.example_inputs"),
        Api("torch.export.ExportedProgram.dialect"),
        Api("torch.export.ExportedProgram.verifiers"),
        Api("torch.export.ExportedProgram.module"),
        Api("torch.export.ExportedProgram.run_decompositions"),
        Api("torch.export.ExportedProgram.named_parameters"),
        Api("torch.export.ExportedProgram.named_buffers"),
        Api("torch.export.graph_signature.ExportGraphSignature"),
        Api("torch.export.graph_signature.ExportGraphSignature.input_specs"),
        Api("torch.export.graph_signature.ExportGraphSignature.output_specs"),
        Api("torch.export.graph_signature.ExportGraphSignature.user_inputs"),
        Api("torch.export.graph_signature.ExportGraphSignature.user_outputs"),
        Api("torch.export.graph_signature.ExportGraphSignature.parameters"),
        Api("torch.export.graph_signature.ExportGraphSignature.buffers"),
        Api("torch.export.graph_signature.ExportGraphSignature.buffers_to_mutate"),
        Api("torch.export.graph_signature.InputKind"),
        Api("torch.export.graph_signature.OutputKind"),
        Api("torch.export.graph_signature.InputSpec"),
        Api("torch.export.graph_signature.OutputSpec"),
        Api("torch.export.exported_program.ModuleCallEntry"),
        Api("torch.export.dynamic_shapes.Dim"),
        Api("torch.export.dynamic_shapes.dims"),
        Api("torch.export.dynamic_shapes.ShapesCollection"),
        Api("torch.export.dynamic_shapes.ShapesCollection.dynamic_shapes"),
        Api("torch.export.dynamic_shapes.AdditionalInputs"),
        Api("torch.export.dynamic_shapes.AdditionalInputs.add"),
        Api("torch.export.dynamic_shapes.AdditionalInputs.verify"),
        Api("torch.export.exported_program.default_decompositions"),
        Api("torch.export.decomp_utils.CustomDecompTable"),
        Api("torch.export.decomp_utils.CustomDecompTable.pop"),
        Api("torch.export.save"),
        Api("torch.export.load"),
        Api("torch.export.pt2_archive.is_pt2_package"),
        Api("torch.export.unflatten.unflatten"),
        Api(
            "torch.export.UnflattenedModule",
            url=f"{_GUIDE}/export/api_reference.html",
        ),
        Api("torch.export.unflatten.FlatArgsAdapter"),
        Api("torch.export.unflatten.FlatArgsAdapter.adapt"),
        Api("torch.export.register_dataclass"),
        Api("torch.export.draft_export"),
        Api("torch.cond", stability="prototype"),
    ),
    docs=(
        f"{_GUIDE}/export.html",
        f"{_GUIDE}/export/programming_model.html",
        f"{_GUIDE}/export/draft_export.html",
        f"{_GUIDE}/export/pt2_archive.html",
        f"{_GUIDE}/export/ir_spec.html",
        "https://docs.pytorch.org/executorch/stable/",
        "https://docs.pytorch.org/docs/2.15/onnx.html",
    ),
)


class SmallConvNet(nn.Module):
    """Convolution, batch norm, pooling and a linear head: parameters and buffers."""

    def __init__(self, channels: int = 4, classes: int = 3) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, channels, 3, padding=1)
        self.bn = nn.BatchNorm2d(channels)
        self.head = nn.Linear(channels, classes)
        self.register_buffer("scale", torch.tensor(2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.bn(self.conv(x)))
        return self.head(h.mean((2, 3))) * self.scale


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.linear(x))


class TwoStage(nn.Module):
    """An encoder submodule and a head, to show unflattening."""

    def __init__(self) -> None:
        super().__init__()
        self.enc = Encoder()
        self.head = nn.Linear(8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.enc(x))


# Dataclasses used as inputs or outputs must be importable module-level classes:
# export stores their qualified name in the program's calling convention.
@dataclass
class Batch:
    image: torch.Tensor
    mask: torch.Tensor


@dataclass
class Stats:
    total: torch.Tensor
    count: torch.Tensor


def _quiet() -> contextlib.ExitStack:
    """Silence stdout and stderr: export logs warnings and prints graphs on failure."""
    stack = contextlib.ExitStack()
    sink = io.StringIO()
    stack.enter_context(contextlib.redirect_stdout(sink))
    stack.enter_context(contextlib.redirect_stderr(sink))
    stack.enter_context(warnings.catch_warnings())
    warnings.simplefilter("ignore")
    return stack


def _error(err: BaseException, lines: int = 4, width: int = 240) -> str:
    """The start of a real error message, without the generic advice that follows."""
    kept = [
        line[:width]
        for line in str(err).strip().splitlines()
        if line.strip() and not line.startswith("The error above occurred")
    ][:lines]
    return f"{type(err).__name__}: " + "\n".join(kept)


def _target(target: Any) -> str:
    text = str(target)
    return getattr(target, "__name__", text) if text.startswith("<") else text


def _rows(ep: torch.export.ExportedProgram) -> list[dict[str, Any]]:
    """The exported graph as plain rows, with the tensor shape each node produces."""
    rows = []
    for node in ep.graph.nodes:
        value = node.meta.get("val")
        shape = "×".join(str(d) for d in value.shape) if isinstance(value, torch.Tensor) else ""
        rows.append(
            {
                "name": node.name,
                "op": node.op,
                "target": _target(node.target),
                "inputs": [arg.name for arg in node.all_input_nodes],
                "shape": shape if isinstance(value, torch.Tensor) else "",
            }
        )
    return rows


def _op_counts(ep: torch.export.ExportedProgram) -> dict[str, int]:
    counts = Counter(_target(node.target) for node in ep.graph.nodes if node.op == "call_function")
    return dict(counts.most_common())


def _input_shapes(ep: torch.export.ExportedProgram) -> dict[str, str]:
    """Shapes of the user inputs as export recorded them, symbols included."""
    user = set(ep.graph_signature.user_inputs)
    return {
        node.name: str(tuple(node.meta["val"].shape))
        for node in ep.graph.nodes
        if node.op == "placeholder" and node.name in user
    }


@demo("An ExportedProgram, piece by piece")
def exported_program(batch: int = 2, size: int = 8) -> dict[str, Any]:
    """Export a small conv net and look at everything the result carries."""
    torch.manual_seed(0)
    model = SmallConvNet().eval()
    x = torch.randn(batch, 1, size, size)
    ep = torch.export.export(model, (x,))
    signature: ExportGraphSignature = ep.graph_signature

    def describe(spec: InputSpec | OutputSpec) -> dict[str, str]:
        return {
            "graph name": spec.arg.name,
            "kind": spec.kind.name,
            "refers to": spec.target or "(the caller)",
        }

    # Parameters and buffers are "lifted": they become graph inputs, and the
    # signature records which input is which. The graph itself holds no weights.
    inputs = [describe(spec) for spec in signature.input_specs]
    outputs = [describe(spec) for spec in signature.output_specs]
    kinds = {
        InputKind.PARAMETER: "parameter",
        InputKind.BUFFER: "buffer",
        InputKind.CONSTANT_TENSOR: "constant",
        InputKind.USER_INPUT: "user input",
    }
    calls: list[ModuleCallEntry] = ep.module_call_graph
    return {
        "type": type(ep).__name__,
        "code": ep.graph_module.print_readable(print_output=False),
        "nodes": _rows(ep),
        "node kinds": {
            spec.arg.name: kinds.get(spec.kind, "user input") for spec in signature.input_specs
        },
        "inputs": inputs,
        "outputs": outputs,
        "signature": {
            "user_inputs": signature.user_inputs,
            "user_outputs": signature.user_outputs,
            "parameters": signature.parameters,
            "buffers": signature.buffers,
        },
        "state_dict": {name: tuple(t.shape) for name, t in ep.state_dict.items()},
        "facts": {
            # No dynamic_shapes were given, so every size is a constant and
            # there is nothing to constrain.
            "range_constraints": str(ep.range_constraints),
            # The calling convention: how (args, kwargs) flatten into graph inputs.
            "call_spec.in_spec": str(ep.call_spec.in_spec).replace("\n", ""),
            # The original module hierarchy, kept so unflatten can rebuild it.
            "module_call_graph": [entry.fqn or "(root)" for entry in calls],
            "every output is a USER_OUTPUT": all(
                spec.kind == OutputKind.USER_OUTPUT for spec in signature.output_specs
            ),
            "example_inputs shapes": [tuple(t.shape) for t in ep.example_inputs[0]],
            "dialect": ep.dialect,
            "verifiers": [v.__name__ for v in ep.verifiers],
            "named_parameters": [name for name, _ in ep.named_parameters()],
            "named_buffers": [name for name, _ in ep.named_buffers()],
            "ep.module()(x) equals model(x)": torch.allclose(ep.module()(x), model(x)),
        },
    }


@demo("Strict and non-strict tracing")
def strict_or_not() -> list[dict[str, Any]]:
    """Export the same modules with strict=False (the default) and strict=True.

    Non-strict runs the real Python interpreter on fake tensors. Strict analyses
    the bytecode with TorchDynamo first, which rejects Python it cannot follow.
    """

    class CallsCLibrary(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # An opaque C function. Non-strict simply runs it and bakes in the
            # number; Dynamo cannot look inside and refuses.
            return x * (zlib.crc32(b"abc") % 5 + 1)

    class CountsCalls(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Runs once, during tracing: the graph adds the constant 1 forever.
            # Export then restores the attribute, so the module still says 0.
            self.calls += 1
            return x + self.calls

    class UsesGenerator(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return sum(x * i for i in range(3))

    x = torch.ones(2)
    rows = []
    for cls in (CallsCLibrary, CountsCalls, UsesGenerator):
        for strict in (False, True):
            module = cls()
            try:
                with _quiet():
                    ep = torch.export.export(module, (x,), strict=strict)
                outcome = "exported"
                ops = ", ".join(_op_counts(ep))
                # Whatever Python computed during tracing is a constant in the
                # graph: calling the program twice does not count twice.
                first, second = ep.module()(x), ep.module()(x)
                result = f"{first.tolist()} then {second.tolist()}"
            except Exception as err:
                outcome, ops, result = _error(err, lines=1, width=70), "", ""
            rows.append(
                {
                    "module": cls.__name__,
                    "strict": strict,
                    "outcome": outcome,
                    "operators": ops,
                    "two calls return": result,
                    "self.calls after export": getattr(module, "calls", ""),
                }
            )
    return rows


class _Paired(nn.Module):
    """Two inputs whose first dimensions are related: y has twice as many rows as x."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 3)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + y.reshape(x.shape[0], 2, 3).sum(1)


@demo("Dynamic shapes with named Dims")
def named_dims(low: int = 2, high: int = 64) -> dict[str, Any]:
    """Declare a batch dimension with a range, and a second one derived from it."""
    torch.manual_seed(0)
    model = _Paired()
    x, y = torch.randn(5, 4), torch.randn(10, 3)

    static = torch.export.export(model, (x, y))
    batch = Dim("batch", min=low, max=high)
    # A derived dim (a linear expression of another Dim) states the relation
    # between the inputs, so export can verify it and enforce it at run time.
    ep = torch.export.export(model, (x, y), dynamic_shapes={"x": {0: batch}, "y": {0: 2 * batch}})

    def attempt(program: torch.export.ExportedProgram, rows: int, other: int) -> str:
        try:
            out = program.module()(torch.randn(rows, 4), torch.randn(other, 3))
            return f"ok, output {tuple(out.shape)}"
        except Exception as err:
            return _error(err, lines=1)

    # dims() creates several Dims at once, sharing the same bounds.
    rows, cols = torch.export.dims("rows", "cols", min=1, max=100)
    return {
        "static input shapes": _input_shapes(static),
        "dynamic input shapes": _input_shapes(ep),
        "range_constraints": {str(k): str(v) for k, v in ep.range_constraints.items()},
        "calls": {
            "static program, batch 7": attempt(static, 7, 14),
            "dynamic program, batch 7": attempt(ep, 7, 14),
            "y is not 2 * batch": attempt(ep, 7, 13),
            f"batch {high + 1}, above max": attempt(ep, high + 1, 2 * (high + 1)),
            f"batch {low - 1}, below min": attempt(ep, low - 1, 2 * (low - 1)),
        },
        "torch.export.dims('rows', 'cols', min=1, max=100)": f"{rows!r}, {cols!r}",
        "a derived dim": repr(2 * rows + 1),
    }


@demo("Dim hints and the errors of a wrong promise")
def dim_hints() -> dict[str, Any]:
    """Dim.AUTO, Dim.DYNAMIC and Dim.STATIC, and what happens when the code disagrees."""

    class Concat(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.cat([x, y], 0).sum(1)

    class Specializes(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Branching on a size pins that size to the example's value.
            return x.reshape(2, -1) if x.shape[0] == 4 else x

    class Adds(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x + y

    def try_export(module: nn.Module, args: tuple, shapes: Any) -> str:
        try:
            with _quiet():
                ep = torch.export.export(module, args, dynamic_shapes=shapes)
            return str(_input_shapes(ep))
        except Exception as err:
            return _error(err, lines=4)

    a, b = torch.randn(3, 4), torch.randn(5, 4)
    hints = {}
    for name in ("AUTO", "DYNAMIC", "STATIC"):
        hint = getattr(Dim, name)
        # With a hint export works the relations out itself: here it finds that
        # the second dimensions of x and y must be equal and gives them one symbol.
        hints[f"Dim.{name} on every dimension"] = try_export(
            Concat(), (a, b), {"x": (hint, hint), "y": (hint, hint)}
        )
    four = (torch.randn(4, 3),)
    wrong = {
        # AUTO means "dynamic if possible": a specialized dimension is accepted.
        "code specializes, Dim.AUTO": try_export(
            Specializes(), four, {"x": (Dim.AUTO, Dim.STATIC)}
        ),
        # DYNAMIC and a named Dim are promises; breaking one is an error.
        "code specializes, Dim.DYNAMIC": try_export(
            Specializes(), four, {"x": (Dim.DYNAMIC, Dim.STATIC)}
        ),
        "code specializes, Dim('n')": try_export(Specializes(), four, {"x": {0: Dim("n")}}),
        # Two independent named Dims on tensors that are added: they must be equal,
        # and the message suggests the fix.
        "x + y with unrelated Dims": try_export(
            Adds(), (a, a.clone()), {"x": {0: Dim("n")}, "y": {0: Dim("m")}}
        ),
    }
    return {"hints": hints, "broken promises": wrong}


@demo("ShapesCollection and AdditionalInputs")
def shape_helpers() -> dict[str, Any]:
    """Two helpers that build the dynamic_shapes specification for you."""

    class Nested(nn.Module):
        def forward(self, inp: dict[str, Any]) -> tuple[torch.Tensor, ...]:
            return inp["x"] * 1, inp["others"][0] * 2, inp["others"][1] * 3

    class Concat(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.cat([x, y], 0).sum(1)

    tx, ty, tz = torch.randn(3, 4, 8), torch.randn(6), torch.randn(6)
    args = ({"x": tx, "others": [ty, tz]},)
    dim = Dim("dim")
    # dynamic_shapes normally mirrors the nesting of the inputs. A
    # ShapesCollection is keyed by the tensors themselves instead.
    collection = torch.export.ShapesCollection()
    collection[tx] = (dim, dim + 1, 8)
    collection[ty] = {0: dim * 2}
    with _quiet():
        nested_spec = collection.dynamic_shapes(Nested(), args)
        ep_nested = torch.export.export(Nested(), args, dynamic_shapes=collection)

    # AdditionalInputs infers dynamism from examples: a dimension that differs
    # between the example calls becomes dynamic, the rest stay static.
    a, b = torch.randn(3, 4), torch.randn(5, 4)
    more = torch.export.AdditionalInputs()
    more.add((a, b))
    more.add((torch.randn(6, 4), torch.randn(2, 4)))
    with _quiet():
        inferred = more.dynamic_shapes(Concat(), (a, b))
        ep_concat = torch.export.export(Concat(), (a, b), dynamic_shapes=more)
        # verify() runs the exported program on every added example.
        more.verify(ep_concat)
    return {
        "ShapesCollection as a nested spec": str(nested_spec),
        "ShapesCollection: input shapes": _input_shapes(ep_nested),
        "AdditionalInputs inferred": str(inferred),
        "AdditionalInputs: input shapes": _input_shapes(ep_concat),
        "AdditionalInputs.verify passed": True,
    }


@demo("Decompositions: from Training IR to core ATen")
def decompositions(train_mode: bool = True) -> dict[str, Any]:
    """Count operators before and after run_decompositions with three tables."""
    torch.manual_seed(0)
    model = SmallConvNet().train(train_mode)
    x = torch.randn(2, 1, 8, 8)
    training_ir = torch.export.export(model, (x,))
    # An empty table: only functionalize (remove in-place updates), decompose nothing.
    inference_ir = training_ir.run_decompositions({})
    # No table: the default one, which lowers everything to the core ATen set.
    core = training_ir.run_decompositions()

    # A custom table starts from the default and is edited like a dict. Removing
    # an entry keeps that operator whole, which a backend with a fast native
    # linear layer would want.
    table = torch.export.default_decompositions()
    table.pop(torch.ops.aten.linear.default)
    keep_linear = training_ir.run_decompositions(table)

    stages = {
        "Training IR (export)": training_ir,
        "Inference IR ({})": inference_ir,
        "core ATen (default)": core,
        "custom: keep linear": keep_linear,
    }
    expected = model(x) if not train_mode else None
    return {
        "operator counts": {name: _op_counts(ep) for name, ep in stages.items()},
        "default table is a CustomDecompTable": isinstance(table, CustomDecompTable),
        "default table size": len(torch.export.default_decompositions()),
        "dialect": {name: ep.dialect for name, ep in stages.items()},
        # In training mode batch norm updates its running statistics. Training IR
        # shows that as an in-place op; after functionalization the new values
        # are extra graph outputs, recorded in the signature.
        "in-place operators": {
            name: [op for op in _op_counts(ep) if "." in op and op.split(".")[1].endswith("_")]
            for name, ep in stages.items()
        },
        "buffers_to_mutate": {
            name: sorted(ep.graph_signature.buffers_to_mutate.values())
            for name, ep in stages.items()
        },
        "outputs equal (eval mode only)": {
            name: torch.allclose(ep.module()(x), expected, atol=1e-6) for name, ep in stages.items()
        }
        if expected is not None
        else "skipped: train-mode batch norm changes its buffers on every call",
    }


@demo("Round trip: ep.module(), save and load")
def save_and_load(note: str = "trained on synthetic data") -> dict[str, Any]:
    """Run the program as a module again, save it to a .pt2 file and load it back."""
    torch.manual_seed(0)
    model = TwoStage().eval()
    x = torch.randn(3, 4)
    ep = torch.export.export(model, (x,), dynamic_shapes={"x": {0: Dim("batch")}})
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "two_stage.pt2"
        # extra_files travel inside the archive: a place for labels or a config.
        torch.export.save(ep, path, extra_files={"notes.txt": note})
        size = path.stat().st_size
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
        # Loading needs no TwoStage class: the archive holds graph and weights.
        # Asking for an extra file means passing its name with an empty value.
        extra = {"notes.txt": ""}
        loaded = torch.export.load(path, extra_files=extra)
        # On Windows, torch 2.15's is_pt2_package returns False even for a
        # valid package: it splits zip entry names on os.path.sep, a backslash
        # there, while zip names always use "/".
        recognised = is_pt2_package(str(path))
    runnable = loaded.module()
    bigger = torch.randn(7, 4)
    return {
        "type(ep.module())": type(ep.module()).__name__,
        "file size in bytes": size,
        "is a zip file with these entries": names,
        "is_pt2_package": recognised,
        "extra file read back": extra["notes.txt"],
        "loaded equals original": torch.allclose(runnable(x), model(x)),
        "loaded works at another batch size": torch.allclose(runnable(bigger), model(bigger)),
        "state_dict keys survive": list(loaded.state_dict) == list(model.state_dict()),
    }


class _DictArgs(FlatArgsAdapter):
    """Accepts a call with one dict where the program was exported with two tensors."""

    def __init__(self) -> None:
        self.calls = 0

    def adapt(
        self,
        target_spec: Any,
        input_spec: Any,
        input_args: list[Any],
        metadata: dict[str, Any] | None = None,
        obj: Any | None = None,
    ) -> list[Any]:
        # The flat list already holds the tensors in the right order here, so
        # there is nothing to reorder; a real adapter would fill in or drop
        # entries until the list matches target_spec.
        self.calls += 1
        return input_args


@demo("unflatten: get the module hierarchy back and swap a part")
def unflatten_and_swap() -> dict[str, Any]:
    """torch.export.unflatten rebuilds submodules, which can then be replaced."""
    torch.manual_seed(0)
    model = TwoStage().eval()
    x = torch.randn(3, 4)
    ep = torch.export.export(model, (x,))
    tree = torch.export.unflatten(ep)
    is_unflattened = isinstance(tree, torch.export.UnflattenedModule)
    children = {name: type(child).__name__ for name, child in tree.named_children()}
    same = torch.allclose(tree(x), model(x))

    class Zeros(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros(x.shape[0], 8)

    # The flat graph cannot be edited by module name; the unflattened one can.
    tree.enc = Zeros()
    swapped = torch.allclose(tree(x), model.head(torch.zeros(3, 8)))

    class Scaled(nn.Module):
        def forward(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            return x * scale

    scale = torch.tensor(2.0)
    ep_scaled = torch.export.export(Scaled(), (x, scale))
    adapter = _DictArgs()
    adapted = torch.export.unflatten(ep_scaled, flat_args_adapter=adapter)
    # The mismatch is also printed to stdout before the adapter is asked.
    with _quiet():
        try:
            torch.export.unflatten(ep_scaled)({"x": x, "scale": scale})
            without = "ran"
        except Exception as err:
            without = _error(err, lines=1, width=120)
        out = adapted({"x": x, "scale": scale})
    return {
        "isinstance(tree, UnflattenedModule)": is_unflattened,
        "children": children,
        "unflattened equals original": same,
        "after swapping enc for zeros": swapped,
        "call with a different input structure, no adapter": without,
        "with a FlatArgsAdapter": f"adapt() called {adapter.calls} time(s)",
        "adapted result correct": torch.allclose(out, x * scale),
    }


@demo("Dataclasses and nested containers as inputs")
def pytree_inputs() -> dict[str, Any]:
    """Export a module whose inputs and outputs are dataclasses, dicts and lists."""

    class Masked(nn.Module):
        def forward(self, batch: Batch, extra: dict[str, list[torch.Tensor]]) -> Stats:
            total = (batch.image * batch.mask).sum(1) + extra["bias"][0]
            return Stats(total=total, count=batch.mask.sum(1))

    # Dicts, lists and tuples are understood out of the box; a dataclass must be
    # registered so export knows how to flatten it into tensors and back.
    for cls in (Batch, Stats):
        # The registry is process-wide and warns when a class is registered a
        # second time, which happens whenever this demo is run again.
        if cls not in pytree.SUPPORTED_NODES:
            torch.export.register_dataclass(cls, serialized_type_name=f"torch_tour.{cls.__name__}")

    @dataclass
    class Unregistered:
        image: torch.Tensor

    class Plain(nn.Module):
        def forward(self, item: Unregistered) -> torch.Tensor:
            return item.image * 2

    try:
        torch.export.export(Plain(), (Unregistered(torch.ones(2)),))
        unregistered = "exported"
    except Exception as err:
        # Keep the advice, drop the long class path in front of it.
        advice = ". ".join(str(err).split(". ")[1:3])
        unregistered = f"ValueError: Unsupported input type ... {advice}."

    batch = Batch(image=torch.arange(10.0).reshape(2, 5), mask=torch.ones(2, 5))
    extra = {"bias": [torch.tensor(1.0)]}
    ep = torch.export.export(Masked(), (batch, extra))
    out = ep.module()(batch, extra)
    return {
        "unregistered dataclass": unregistered,
        # Every leaf tensor became one flat graph input, named after its path.
        "flat graph inputs": ep.graph_signature.user_inputs,
        "flat graph outputs": ep.graph_signature.user_outputs,
        "type of the result": type(out).__name__,
        "total": out.total.tolist(),
        "count": out.count.tolist(),
    }


@demo("What export refuses, torch.cond, and draft_export")
def refused_and_fixed() -> dict[str, Any]:
    """Data-dependent control flow: the real error, the fix, and the diagnostic tool."""

    class Branchy(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.sum() > 0:
                return x.cos()
            return x.sin()

    class WithCond(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.cond(x.sum() > 0, lambda t: t.cos(), lambda t: t.sin(), (x,))

    positive, negative = torch.ones(3), -torch.ones(3)
    try:
        # torch.compile would break the graph here and carry on in Python.
        # export has no Python to fall back to, so it must refuse.
        with _quiet():
            torch.export.export(Branchy(), (positive,))
        refusal = "exported"
    except Exception as err:
        refusal = _error(err, lines=1, width=200)

    fixed = torch.export.export(WithCond(), (positive,))
    runnable = fixed.module()

    # draft_export always returns a program: it follows the path the example
    # takes, inserts runtime asserts for what it assumed, and reports the issues.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        saved = os.environ.get("TORCH_TRACE")
        # draft_export writes a trace log for the tlparse tool into the folder
        # named by TORCH_TRACE (the system temp folder by default).
        os.environ["TORCH_TRACE"] = folder
        try:
            with _quiet():
                draft = torch.export.draft_export(Branchy(), (positive,))
        finally:
            if saved is None:
                del os.environ["TORCH_TRACE"]
            else:
                os.environ["TORCH_TRACE"] = saved
    report = draft._report
    draft_module = draft.module()
    try:
        draft_module(negative)
        other_branch = "ran"
    except Exception as err:
        other_branch = _error(err, lines=1, width=160)
    return {
        "export of an if on tensor data": refusal,
        "with torch.cond: submodules in the graph": [
            name for name, _ in fixed.graph_module.named_children()
        ],
        "cond program follows the data": bool(
            torch.equal(runnable(positive), positive.cos())
            and torch.equal(runnable(negative), negative.sin())
        ),
        "draft_export: report.successful()": report.successful(),
        "draft_export: failures": [str(f.failure_type) for f in report.failures],
        "draft program on the example input": torch.equal(draft_module(positive), positive.cos()),
        "draft program on the other branch": other_branch,
        "draft operators": ", ".join(_op_counts(draft)),
    }


@demo("Training an exported program", slow=True, fast={"steps": 10})
def train_exported(
    steps: int = 60, lr: float = 0.02, writer: SummaryWriter | None = None
) -> Iterator[Step]:
    """Export in train mode, then optimize the exported module's own parameters.

    The default export output is the Training IR: dropout and batch norm are in
    the graph in the mode the module had at export time, and autograd works on it.
    """
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(2, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Dropout(0.1), nn.Linear(16, 1)
    ).train()
    x = torch.randn(128, 2)
    y = x[:, :1] * x[:, 1:]
    ep = torch.export.export(model, (x,), dynamic_shapes=({0: Dim("batch")},))
    # ep.module() owns copies of the parameters as real nn.Parameters. Its mode
    # is fixed: calling .train() or .eval() on it raises NotImplementedError.
    trainable = ep.module()
    optimizer = torch.optim.Adam(trainable.parameters(), lr=lr)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(trainable(x), y)
        loss.backward()
        norm = grad_norm(trainable.parameters())
        optimizer.step()
        if writer is not None:
            writer.add_scalar("train/loss", loss.item(), step)
        yield Step(
            step=step,
            loss=loss.item(),
            lr=lr,
            grad_norm=norm,
            seconds=time.perf_counter() - start,
            # The batch norm counter is a buffer of the exported module and
            # advances with every call, as it would in the original.
            metrics={"bn batches tracked": float(trainable.get_buffer("1.num_batches_tracked"))},
        )
    if writer is not None:
        writer.flush()


@demo("torch.export or torch.compile?")
def export_versus_compile() -> list[dict[str, str]]:
    """The same function under both, where it contains something untraceable."""

    class Mixed(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = torch.sin(x)
            if y.sum() > 0:  # data-dependent: cannot be captured in one graph
                y = y * 2
            return torch.cos(y)

    x = torch.ones(3)
    try:
        report = torch._dynamo.explain(Mixed())(x)
        compiled = f"runs: {report.graph_count} graphs joined by Python"
    finally:
        torch.compiler.reset()
    try:
        with _quiet():
            torch.export.export(Mixed(), (x,))
        exported = "exported"
    except Exception as err:
        exported = f"refuses: {type(err).__name__}"
    return [
        {
            "question": "When does tracing happen?",
            "torch.compile": "at the first call, and again when a guard fails",
            "torch.export": "once, ahead of time, from example inputs",
        },
        {
            "question": "Untraceable code (this module)",
            "torch.compile": compiled,
            "torch.export": exported,
        },
        {
            "question": "What do you get?",
            "torch.compile": "the same callable, faster; needs the Python source",
            "torch.export": "an ExportedProgram: a graph and weights, savable as .pt2",
        },
        {
            "question": "Who consumes it?",
            "torch.compile": "a backend in this process (inductor by default)",
            "torch.export": "ExecuTorch, torch.onnx.export, AOTInductor (core/36, core/37)",
        },
        {
            "question": "Shapes",
            "torch.compile": "specialize, then recompile more generally",
            "torch.export": "static unless declared with dynamic_shapes",
        },
    ]
