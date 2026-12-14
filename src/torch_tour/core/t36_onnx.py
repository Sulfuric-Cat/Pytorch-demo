"""core/36 · ONNX export.

ONNX is the interchange format most inference runtimes read. torch.onnx.export
first captures the model with torch.export and then translates the ATen graph to
ONNX operators, so everything learned about exported programs (static shapes by
default, no data-dependent Python branches) applies here too. The topic checks
every exported model against ONNX Runtime, because a file that loads is not yet
a file that computes the same numbers.

Docs: https://docs.pytorch.org/docs/2.15/onnx.html
      https://docs.pytorch.org/docs/2.15/onnx_export.html
      https://docs.pytorch.org/docs/2.15/onnx_ops.html
      https://docs.pytorch.org/docs/2.15/onnx_verification.html
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import re
import tempfile
import warnings
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.onnx.verification import VerificationInfo, verify_onnx_program

from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

onnx = optional_import("onnx")
onnxruntime = optional_import("onnxruntime")
onnxscript = optional_import("onnxscript")

TOPIC = Topic(
    id="core/36",
    title="ONNX export",
    summary=(
        "Exporting with torch.onnx.export (the torch.export-based exporter), what an "
        "ONNXProgram holds, dynamic batch sizes, checking the result against ONNX Runtime, "
        "the debugging options, and custom operators and translations."
    ),
    requires=("lib:onnx", "lib:onnxruntime", "lib:onnxscript"),
    apis=(
        Api("torch.onnx.export"),
        Api("torch.onnx.ONNXProgram"),
        Api("torch.onnx.ONNXProgram.model_proto"),
        Api("torch.onnx.ONNXProgram.save"),
        Api("torch.onnx.ONNXProgram.optimize"),
        Api("torch.onnx.ONNXProgram.apply_weights"),
        Api("torch.onnx.ONNXProgram.compute_values"),
        Api("torch.onnx.ONNXProgram.call_reference"),
        Api("torch.onnx.ONNXProgram.rename_axes"),
        Api("torch.onnx.ONNXProgram.initialize_inference_session"),
        Api("torch.onnx.ONNXProgram.release"),
        Api("torch.onnx.ExportableModule"),
        Api("torch.onnx.ExportableModule.example_arguments"),
        Api("torch.onnx.ExportableModule.input_names"),
        Api("torch.onnx.ExportableModule.output_names"),
        Api("torch.onnx.ExportableModule.dynamic_shapes"),
        Api("torch.onnx.ExportableModule.to_onnx"),
        Api("torch.onnx.InputObserver"),
        Api("torch.onnx.InputObserver.num_obs"),
        Api("torch.onnx.InputObserver.infer_arguments"),
        Api("torch.onnx.InputObserver.infer_dynamic_shapes"),
        Api("torch.onnx.InputObserver.check_discrepancies"),
        Api("torch.onnx.OnnxExporterError"),
        Api("torch.onnx.is_in_onnx_export"),
        Api("torch.onnx.ops.symbolic"),
        Api("torch.onnx.ops.attention"),
        Api("torch.onnx.ops.aten_decompositions"),
        Api("torch.onnx.verification.verify_onnx_program"),
        Api("torch.onnx.verification.VerificationInfo"),
        Api("torch.onnx.verification.VerificationInfo.asdict"),
        Api("torch.onnx.verification.VerificationInfo.from_tensors"),
        Api("torch.onnx.testing.assert_onnx_program"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/onnx.html",
        "https://docs.pytorch.org/docs/2.15/onnx_export.html",
        "https://docs.pytorch.org/docs/2.15/onnx_ops.html",
        "https://docs.pytorch.org/docs/2.15/onnx_verification.html",
        "https://onnxruntime.ai/docs/",
    ),
)


class SmallConvNet(nn.Module):
    """Convolution, batch norm, pooling, linear head and softmax."""

    def __init__(self, channels: int = 4, classes: int = 3) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, channels, 3, padding=1)
        self.bn = nn.BatchNorm2d(channels)
        self.head = nn.Linear(channels, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.bn(self.conv(x)))
        return torch.softmax(self.head(h.mean((2, 3))), -1)


class Scorer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).tanh()


class ExportableScorer(torch.onnx.ExportableModule):
    """A module that carries its own export recipe.

    The example inputs, names and dynamic axes live next to the model instead
    of being repeated at every call of torch.onnx.export.
    """

    def __init__(self) -> None:
        super().__init__()
        self.model = Scorer()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def example_arguments(self) -> tuple[tuple[torch.Tensor, ...], dict[str, Any] | None]:
        return (torch.zeros(3, 4),), None

    def input_names(self) -> tuple[str, ...]:
        return ("features",)

    def output_names(self) -> tuple[str, ...]:
        return ("scores",)

    def dynamic_shapes(self) -> tuple[dict[int, str], ...]:
        return ({0: "batch"},)


def _export(*args: Any, **kwargs: Any) -> tuple[torch.onnx.ONNXProgram, str]:
    """torch.onnx.export without its console output; the text is returned instead.

    The exporter prints one progress line per stage to stdout and warns about
    version conversions; a notebook cell should show only what the demo returns.
    """
    log = io.StringIO()
    with (
        contextlib.redirect_stdout(log),
        contextlib.redirect_stderr(log),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        program = torch.onnx.export(*args, dynamo=True, **kwargs)
    return program, log.getvalue()


def _quiet(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        return fn(*args, **kwargs)


def _ops(program: torch.onnx.ONNXProgram) -> dict[str, int]:
    """How often each ONNX operator occurs; custom domains are written as domain::Op."""
    counts = Counter(
        (f"{node.domain}::" if node.domain else "") + node.op_type
        for node in program.model_proto.graph.node
    )
    return dict(counts.most_common())


def _dims(value: Any) -> list[Any]:
    """Shape of a graph input or output: ints for fixed sizes, names for dynamic ones."""
    return [d.dim_param or d.dim_value for d in value.type.tensor_type.shape.dim]


def _model_and_input(batch: int = 2, size: int = 8) -> tuple[nn.Module, torch.Tensor]:
    torch.manual_seed(0)
    model = SmallConvNet().eval()
    # Give batch norm non-trivial statistics, so folding it into the
    # convolution is a real change of the weights.
    with torch.no_grad():
        model.bn.running_mean.uniform_(-0.5, 0.5)
        model.bn.running_var.uniform_(0.5, 1.5)
    return model, torch.randn(batch, 1, size, size)


@demo("torch.onnx.export and the ONNXProgram", slow=True)
def onnx_program_tour(batch: int = 2, size: int = 8) -> dict[str, Any]:
    """Export a small conv net with a dynamic batch size and look at what comes back."""
    model, x = _model_and_input(batch, size)
    # dynamic_shapes follows torch.export; a string names the ONNX axis.
    program, log = _export(
        model,
        (x,),
        input_names=["image"],
        output_names=["probs"],
        dynamic_shapes=({0: "batch"},),
    )
    proto = program.model_proto
    # The program is callable with torch tensors; it runs ONNX Runtime underneath.
    # The session is created on the first call, or explicitly like this, and
    # holds memory until release().
    program.initialize_inference_session()
    (out,) = program(x)
    other = torch.randn(batch + 3, 1, size, size)
    (out_other,) = program(other)
    program.release()
    return {
        "type": type(program).__name__,
        "exporter log": log.strip(),
        "model_proto": {
            "type": type(proto).__name__,
            "ir_version": proto.ir_version,
            "opset": {imp.domain or "ai.onnx": imp.version for imp in proto.opset_import},
            "producer": f"{proto.producer_name} {proto.producer_version}",
            "serialized bytes": proto.ByteSize(),
        },
        "graph inputs": {value.name: _dims(value) for value in proto.graph.input},
        "graph outputs": {value.name: _dims(value) for value in proto.graph.output},
        "initializers (weights)": {
            init.name: list(init.dims) for init in proto.graph.initializer
        },
        "operators": _ops(program),
        # The torch.export program the ONNX graph was translated from is kept.
        "exported_program": type(program.exported_program).__name__,
        "program(x) equals model(x)": torch.allclose(out, model(x), atol=1e-5),
        f"runs at batch {batch + 3} too": torch.allclose(out_other, model(other), atol=1e-5),
    }


@demo("Checking against ONNX Runtime", slow=True, fast={"batches": "1,3"})
def torch_vs_onnxruntime(batches: str = "1,2,7,32") -> dict[str, Any]:
    """Save the model, load the file with onnxruntime alone and compare the numbers.

    `batches` is a comma-separated list of batch sizes to run.
    """
    # Imported here: torch.onnx.testing needs the optional onnx packages.
    from torch.onnx.testing import assert_onnx_program

    model, x = _model_and_input()
    program, _ = _export(
        model, (x,), input_names=["image"], output_names=["probs"], dynamic_shapes=({0: "batch"},)
    )
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "net.onnx"
        # Small models are saved as one file. Above 2 GB, or with
        # external_data=True, the weights go to a second file next to it.
        program.save(path)
        size = path.stat().st_size
        # The checker validates the file against the ONNX specification.
        onnx.checker.check_model(str(path))
        # From here on nothing of PyTorch is needed: this is what a server would do.
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        signature = {
            "inputs": {i.name: f"{i.type} {i.shape}" for i in session.get_inputs()},
            "outputs": {o.name: f"{o.type} {o.shape}" for o in session.get_outputs()},
        }
        generator = torch.Generator().manual_seed(1)
        for batch in [int(b) for b in batches.split(",")]:
            xb = torch.randn(batch, 1, 8, 8, generator=generator)
            (result,) = session.run(None, {"image": xb.numpy()})
            expected = model(xb).detach()
            rows.append(
                {
                    "batch": batch,
                    "output shape": tuple(result.shape),
                    "max abs difference": float((torch.from_numpy(result) - expected).abs().max()),
                }
            )
        # Windows cannot delete the file while a session still has it open.
        del session

    # The same comparison as a library call: it runs the exported program and
    # the ONNX model on the example inputs and reports per-output differences.
    info: VerificationInfo = _quiet(verify_onnx_program, program, (x,))[0]
    # The testing helper raises AssertionError instead of returning numbers.
    _quiet(assert_onnx_program, program, atol=1e-5)
    program.release()
    by_hand = VerificationInfo.from_tensors("demo", torch.ones(3), torch.ones(3) + 1e-3)
    return {
        "file size in bytes": size,
        "onnxruntime session": signature,
        "runs": rows,
        "verify_onnx_program": {
            k: v for k, v in info.asdict().items() if k in ("name", "max_abs_diff", "max_rel_diff")
        },
        "assert_onnx_program passed": True,
        "VerificationInfo.from_tensors(1, 1.001).max_abs_diff": by_hand.max_abs_diff,
    }


@demo("Operator histogram and the optimizer", slow=True)
def operator_histogram(opset_version: int = 20) -> dict[str, Any]:
    """Count ONNX operators with and without graph optimization."""
    model, x = _model_and_input()
    raw, _ = _export(model, (x,), optimize=False, opset_version=opset_version)
    optimized, _ = _export(model, (x,), optimize=True, opset_version=opset_version)
    stages = {"optimize=False": _ops(raw), "optimize=True (default)": _ops(optimized)}
    sizes = {
        "optimize=False": raw.model_proto.ByteSize(),
        "optimize=True (default)": optimized.model_proto.ByteSize(),
    }
    (a,), (b,) = raw(x), optimized(x)
    # optimize() can also be called later; it works in place on the program.
    raw.optimize()
    stages["after raw.optimize()"] = _ops(raw)
    raw.release()
    optimized.release()
    return {
        "operator counts": stages,
        "serialized bytes": sizes,
        "opset": opset_version,
        # Constant folding merged batch norm into the convolution weights.
        "BatchNormalization survives optimization": "BatchNormalization"
        in stages["optimize=True (default)"],
        "both give the same result": torch.allclose(a, b, atol=1e-5),
    }


@demo("Reports, verification and saving options", slow=True)
def export_options() -> dict[str, Any]:
    """The debugging switches of torch.onnx.export and the ways to save weights."""
    model, x = _model_and_input()
    with tempfile.TemporaryDirectory() as folder:
        # report writes a markdown summary, verify runs ONNX Runtime and compares,
        # dump_exported_program saves the intermediate torch.export program.
        # All artifacts go to artifacts_dir (the working directory by default).
        program, log = _export(
            model,
            (x,),
            report=True,
            verify=True,
            dump_exported_program=True,
            artifacts_dir=folder,
        )
        artifacts = {p.suffix: p.stat().st_size for p in Path(folder).iterdir()}
        report = next(Path(folder).glob("*.md")).read_text(encoding="utf-8")

        saved = {}
        variants: dict[str, dict[str, bool]] = {
            "default": {},
            "include_initializers=False": {"include_initializers": False},
            "keep_initializers_as_inputs=True": {"keep_initializers_as_inputs": True},
            "external_data=True": {"external_data": True},
        }
        for label, options in variants.items():
            target = Path(folder) / "saved" / label.split("=")[0]
            target.mkdir(parents=True)
            program.save(target / "net.onnx", **options)
            proto = onnx.load(str(target / "net.onnx"), load_external_data=False)
            saved[label] = {
                "files": sorted(p.name for p in target.iterdir()),
                "weights in the file": len(proto.graph.initializer),
                "graph inputs": len(proto.graph.input),
            }
    program.release()
    # profile=True additionally needs the pyinstrument package.
    profiler = importlib.util.find_spec("pyinstrument") is not None
    return {
        "stages in the log": [
            line.removeprefix("[torch.onnx] ").removesuffix("... ✅")
            for line in log.splitlines()
            if line.endswith("✅")
        ],
        "artifacts written (suffix: bytes)": artifacts,
        "report head": "\n".join(report.splitlines()[:14]),
        "save variants": saved,
        "profile=True available (needs pyinstrument)": profiler,
    }


@demo("From an ExportedProgram; editing the ONNXProgram", slow=True)
def from_exported_program(axis_name: str = "N") -> dict[str, Any]:
    """Export in two explicit steps, then rename an axis, swap weights and probe values."""
    torch.manual_seed(0)
    model = Scorer().eval()
    x = torch.randn(3, 4)
    # Step 1 is plain torch.export, so the program can be inspected or
    # transformed before it is translated. Step 2 skips tracing entirely.
    ep = torch.export.export(model, (x,), dynamic_shapes=({0: torch.export.Dim("batch")},))
    program, log = _export(ep)
    before = str(program.model.graph.inputs[0].shape)

    # Axis names derived from a Dim are export symbols such as s77.
    symbolic_dim = program.model.graph.inputs[0].shape[0]
    program.rename_axes({symbolic_dim: axis_name})
    after = str(program.model.graph.inputs[0].shape)

    # compute_values evaluates named intermediate values, for debugging.
    names = [node.output[0] for node in program.model_proto.graph.node]
    values = program.compute_values(names, (x,))
    # call_reference uses the slow but simple ONNX reference evaluator, which
    # helps to tell an exporter problem from an ONNX Runtime problem.
    (reference,) = program.call_reference(x)

    # apply_weights replaces initializers by name, e.g. with a newer checkpoint.
    other = Scorer().eval()
    program.apply_weights(other.state_dict())
    (swapped,) = program(x)
    program.release()
    return {
        "stages run": [line for line in log.splitlines() if line.endswith("✅")],
        "input shape before rename_axes": before,
        "input shape after rename_axes": after,
        "intermediate values": {
            name: tuple(v.shape) for name, v in zip(names, values, strict=True)
        },
        "reference evaluator equals torch": torch.allclose(reference, model(x), atol=1e-5),
        "after apply_weights: equals the other model": torch.allclose(swapped, other(x), atol=1e-5),
        "after apply_weights: equals the first model": torch.allclose(swapped, model(x), atol=1e-5),
    }


@demo("ExportableModule and InputObserver", slow=True)
def exportable_and_observer() -> dict[str, Any]:
    """Two helpers that take the bookkeeping out of an export call."""
    torch.manual_seed(0)
    module = ExportableScorer().eval()
    program = _quiet(module.to_onnx)
    described = {
        "inputs": {v.name: str(v.shape) for v in program.model.graph.inputs},
        "outputs": [v.name for v in program.model.graph.outputs],
    }
    program.release()

    # InputObserver watches real calls and derives example arguments and
    # dynamic shapes from them: axes that varied between calls become dynamic.
    model = Scorer().eval()
    observer = torch.onnx.InputObserver()
    with observer(model):
        for batch in (2, 5, 3):
            model(torch.randn(batch, 4))
    args = observer.infer_arguments()
    shapes = observer.infer_dynamic_shapes()
    observed, _ = _export(model, args, dynamic_shapes=shapes)
    # Replays every recorded call through ONNX Runtime and compares outputs.
    checks = _quiet(observer.check_discrepancies, observed)
    observed.release()
    return {
        "ExportableModule.to_onnx()": described,
        "calls observed": observer.num_obs(),
        "inferred example argument shapes": [tuple(a.shape) for a in args],
        "inferred dynamic_shapes": str(shapes),
        "exported input shape": str(observed.model.graph.inputs[0].shape),
        "check_discrepancies": [
            {k: row[k] for k in ("index", "SUCCESS", "abs")} for row in checks
        ],
    }


@demo("Operators ONNX has and torch has not", slow=True)
def custom_operators() -> dict[str, Any]:
    """Emit a node for an operator only the runtime knows, and use torch.onnx.ops."""
    seen: list[bool] = []

    class FancyRelu(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seen.append(torch.onnx.is_in_onnx_export())
            if torch.onnx.is_in_onnx_export():
                # A placeholder node for an operator that only the target
                # runtime implements. It computes nothing here; dtype and shape
                # tell the exporter what the result will look like.
                y = torch.onnx.ops.symbolic(
                    "custom_domain::FancyRelu",
                    (x,),
                    {"alpha": 0.5},
                    dtype=x.dtype,
                    shape=x.shape,
                    version=1,
                )
                return y + 1
            return torch.relu(x) * 0.5 + 1

    class Attention(nn.Module):
        def forward(self, q: torch.Tensor) -> torch.Tensor:
            # torch.onnx.ops also has real operators that mirror recent ONNX
            # ones: they compute in eager mode and export one to one.
            return torch.onnx.ops.attention(q, q, q, q_num_heads=2, kv_num_heads=2)[0]

    x = torch.randn(2, 3)
    FancyRelu()(x)  # an ordinary call: the flag is False
    fancy, _ = _export(FancyRelu(), (x,))

    q = torch.randn(2, 5, 8)
    try:
        _export(Attention(), (q,))
        attention_default = "exported"
    except Exception as err:
        attention_default = f"{type(err).__name__}: {str(err).splitlines()[0]}"
    # The Attention operator entered ONNX with opset 23, newer than the default.
    attention, _ = _export(Attention(), (q,), opset_version=23)
    (attended,) = attention(q)
    fancy.release()
    attention.release()
    return {
        "is_in_onnx_export() seen in forward": {"eager call": seen[0], "during export": seen[1]},
        "symbolic op: operators": _ops(fancy),
        "symbolic op: opsets": {
            imp.domain or "ai.onnx": imp.version for imp in fancy.model_proto.opset_import
        },
        "ops.attention at the default opset": attention_default,
        "ops.attention at opset 23": _ops(attention),
        "attention: onnxruntime equals eager": torch.allclose(attended, Attention()(q), atol=1e-5),
        "decompositions the exporter adds for torch.onnx.ops": len(
            torch.onnx.ops.aten_decompositions()
        ),
    }


@demo("Custom translations and export failures", slow=True)
def custom_translation() -> dict[str, Any]:
    """Override how one ATen operator becomes ONNX, and read the error of a failed export."""

    class Gelu(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.gelu(x)

    class Branchy(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x if x.sum() > 0 else -x

    x = torch.randn(2, 3)
    op = onnxscript.opset18

    def sigmoid_gelu(x: Any, approximate: str = "none") -> Any:
        # The cheaper approximation x * sigmoid(1.702 x), written in ONNX Script.
        return op.Mul(x, op.Sigmoid(op.Mul(x, op.Constant(value_float=1.702))))

    default, _ = _export(Gelu(), (x,))
    # The key is the target of the fx node, as it appears in the exported program.
    custom, _ = _export(
        Gelu(), (x,), custom_translation_table={torch.ops.aten.gelu.default: sigmoid_gelu}
    )
    (approximated,) = custom(x)

    try:
        _export(Branchy(), (x,))
        failure = "exported"
    except torch.onnx.OnnxExporterError as err:
        # Every exporter error derives from OnnxExporterError. The message is
        # colored for terminals; the escape codes are removed for display.
        first = re.sub(r"\x1b\[[0-9;]*m", "", str(err).splitlines()[0])
        failure = f"{type(err).__name__}: {first}"
    default.release()
    custom.release()
    return {
        "gelu, default translation": _ops(default),
        "gelu, custom translation": _ops(custom),
        "custom translation computes x * sigmoid(1.702 x)": torch.allclose(
            approximated, x * torch.sigmoid(1.702 * x), atol=1e-6
        ),
        "data-dependent branch": failure,
    }
