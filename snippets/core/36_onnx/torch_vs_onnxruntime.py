"""Checking against ONNX Runtime

From torch-tour core/36, ONNX export. Runs on its own; needs onnx, onnxruntime, torch.

Generated from src/torch_tour/core/t36_onnx.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import onnx
import onnxruntime
import torch
from torch import nn
from torch.onnx.verification import VerificationInfo, verify_onnx_program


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


def _quiet(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        return fn(*args, **kwargs)


def _model_and_input(batch: int = 2, size: int = 8) -> tuple[nn.Module, torch.Tensor]:
    torch.manual_seed(0)
    model = SmallConvNet().eval()
    # Give batch norm non-trivial statistics, so folding it into the
    # convolution is a real change of the weights.
    with torch.no_grad():
        model.bn.running_mean.uniform_(-0.5, 0.5)
        model.bn.running_var.uniform_(0.5, 1.5)
    return model, torch.randn(batch, 1, size, size)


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
    _quiet(assert_onnx_program, program, rtol=1e-4, atol=1e-5)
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


if __name__ == "__main__":
    from pprint import pprint

    pprint(torch_vs_onnxruntime())
