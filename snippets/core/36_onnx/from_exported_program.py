"""From an ExportedProgram; editing the ONNXProgram

From torch-tour core/36, ONNX export. Runs on its own; needs torch.

Generated from src/torch_tour/core/t36_onnx.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from typing import Any

import torch
from torch import nn


class Scorer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).tanh()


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(from_exported_program())
