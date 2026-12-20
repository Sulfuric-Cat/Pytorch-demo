"""Reports, verification and saving options

From torch-tour core/36, ONNX export. Runs on its own; needs onnx, torch.

Generated from src/torch_tour/core/t36_onnx.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import tempfile
import warnings
from pathlib import Path
from typing import Any

import onnx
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


def _model_and_input(batch: int = 2, size: int = 8) -> tuple[nn.Module, torch.Tensor]:
    torch.manual_seed(0)
    model = SmallConvNet().eval()
    # Give batch norm non-trivial statistics, so folding it into the
    # convolution is a real change of the weights.
    with torch.no_grad():
        model.bn.running_mean.uniform_(-0.5, 0.5)
        model.bn.running_var.uniform_(0.5, 1.5)
    return model, torch.randn(batch, 1, size, size)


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
                "initializer entries": len(proto.graph.initializer),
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


if __name__ == "__main__":
    from pprint import pprint

    pprint(export_options())
