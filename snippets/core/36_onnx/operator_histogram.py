"""Operator histogram, model size and the optimizer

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


def _model_and_input(batch: int = 2, size: int = 8) -> tuple[nn.Module, torch.Tensor]:
    torch.manual_seed(0)
    model = SmallConvNet().eval()
    # Give batch norm non-trivial statistics, so folding it into the
    # convolution is a real change of the weights.
    with torch.no_grad():
        model.bn.running_mean.uniform_(-0.5, 0.5)
        model.bn.running_var.uniform_(0.5, 1.5)
    return model, torch.randn(batch, 1, size, size)


def operator_histogram(model: str = "transformer layer", opset_version: int = 20) -> dict[str, Any]:
    """Count ONNX operators and bytes with and without graph optimization.

    `model` is "conv net" (convolution, batch norm, linear) or "transformer
    layer" (one nn.TransformerEncoderLayer, which shows more reshaping work).
    """
    if model == "conv net":
        net, x = _model_and_input()
    else:
        torch.manual_seed(0)
        # dropout=0 and eval(): export captures the module in its current mode,
        # and a dropout node would make the comparison with onnxruntime random.
        net = nn.TransformerEncoderLayer(16, 2, 32, dropout=0.0, batch_first=True).eval()
        x = torch.randn(2, 5, 16)
    raw, _ = _export(net, (x,), optimize=False, opset_version=opset_version)
    optimized, _ = _export(net, (x,), optimize=True, opset_version=opset_version)
    stages = {"optimize=False": _ops(raw), "optimize=True (default)": _ops(optimized)}
    sizes = {
        "optimize=False": raw.model_proto.ByteSize(),
        "optimize=True (default)": optimized.model_proto.ByteSize(),
    }
    (a,), (b,) = raw(x), optimized(x)
    # optimize() can also be called later; it works in place on the program.
    raw.optimize()
    stages["after raw.optimize()"] = _ops(raw)
    sizes["after raw.optimize()"] = raw.model_proto.ByteSize()
    graph = optimized.model_proto.graph
    weights = {init.name: list(init.dims) for init in graph.initializer}
    # Most of a small model's file is not weights: every node carries
    # metadata_props with its torch source location, module path and fx node.
    metadata = sum(prop.ByteSize() for node in graph.node for prop in node.metadata_props)
    breakdown = {
        "initializers (weights and constants)": sum(i.ByteSize() for i in graph.initializer),
        "node metadata_props": metadata,
        "everything else": optimized.model_proto.ByteSize()
        - metadata
        - sum(i.ByteSize() for i in graph.initializer),
    }
    raw.release()
    optimized.release()
    facts: dict[str, Any] = {
        "opset": opset_version,
        "nodes": {name: sum(counts.values()) for name, counts in stages.items()},
        "parameters in the torch model": sum(p.numel() for p in net.parameters()),
        "weight bytes (float32)": 4 * sum(p.numel() for p in net.parameters()),
        "bytes of the optimized model by part": breakdown,
        "initializers after optimization": weights,
        "both give the same result": torch.allclose(a, b, atol=1e-5),
        "max abs difference to torch": float((b - net(x).detach()).abs().max()),
    }
    if model == "conv net":
        # Constant folding merged batch norm into the convolution: the Conv
        # node keeps its name but its weights are now different numbers.
        facts["BatchNormalization survives optimization"] = (
            "BatchNormalization" in stages["optimize=True (default)"]
        )
    return {"operator counts": stages, "serialized bytes": sizes, "facts": facts}


if __name__ == "__main__":
    from pprint import pprint

    pprint(operator_histogram())
