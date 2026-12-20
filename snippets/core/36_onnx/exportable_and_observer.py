"""ExportableModule and InputObserver

From torch-tour core/36, ONNX export. Runs on its own; needs torch.

Generated from src/torch_tour/core/t36_onnx.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from collections.abc import Callable
from typing import Any

import torch
from torch import nn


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
        "check_discrepancies": [{k: row[k] for k in ("index", "SUCCESS", "abs")} for row in checks],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(exportable_and_observer())
