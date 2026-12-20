"""Custom translations and export failures

From torch-tour core/36, ONNX export. Runs on its own; needs onnxscript, torch.

Generated from src/torch_tour/core/t36_onnx.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import re
import warnings
from collections import Counter
from typing import Any

import onnxscript
import torch
from torch import nn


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
        # The errors of the three export stages (capture, translation,
        # dispatch) derive from OnnxExporterError; errors of onnxscript's
        # version converter do not (see the attention demo). The message is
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


if __name__ == "__main__":
    from pprint import pprint

    pprint(custom_translation())
