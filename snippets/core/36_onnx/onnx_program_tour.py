"""torch.onnx.export and the ONNXProgram

From torch-tour core/36, ONNX export. Runs on its own; needs torch.

Generated from src/torch_tour/core/t36_onnx.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from collections import Counter
from typing import Any

import torch
from torch import nn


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


def _graph_rows(proto: Any) -> list[dict[str, Any]]:
    """An ONNX graph as the rows viz.compiler.fx_mermaid draws.

    ONNX nodes consume and produce named values, not other nodes, so each value
    is mapped to the row that produces it: a graph input, an initializer or a node.
    """
    graph = proto.graph
    producer: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    for value in graph.input:
        producer[value.name] = value.name
        rows.append({"name": value.name, "op": "placeholder", "shape": _dims(value)})
    for init in graph.initializer:
        producer[init.name] = init.name
        rows.append({"name": init.name, "op": "get_attr", "shape": list(init.dims)})
    for node in graph.node:
        for out in node.output:
            producer[out] = node.name
        rows.append(
            {
                "name": node.name,
                "op": "call_function",
                "target": (f"{node.domain}::" if node.domain else "") + node.op_type,
                "inputs": [producer[i] for i in node.input if i in producer],
            }
        )
    for value in graph.output:
        rows.append(
            {
                "name": f"output: {value.name}",
                "op": "output",
                "inputs": [producer[value.name]],
                "shape": _dims(value),
            }
        )
    return rows


def _model_and_input(batch: int = 2, size: int = 8) -> tuple[nn.Module, torch.Tensor]:
    torch.manual_seed(0)
    model = SmallConvNet().eval()
    # Give batch norm non-trivial statistics, so folding it into the
    # convolution is a real change of the weights.
    with torch.no_grad():
        model.bn.running_mean.uniform_(-0.5, 0.5)
        model.bn.running_var.uniform_(0.5, 1.5)
    return model, torch.randn(batch, 1, size, size)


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
        "initializers (weights and constants)": {
            init.name: list(init.dims) for init in proto.graph.initializer
        },
        "graph rows": _graph_rows(proto),
        "operators": _ops(program),
        # The torch.export program the ONNX graph was translated from is kept.
        "exported_program": type(program.exported_program).__name__,
        "program(x) equals model(x)": torch.allclose(out, model(x), atol=1e-5),
        f"runs at batch {batch + 3} too": torch.allclose(out_other, model(other), atol=1e-5),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(onnx_program_tour())
