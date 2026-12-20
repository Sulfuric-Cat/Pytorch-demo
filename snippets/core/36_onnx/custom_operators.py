"""Operators ONNX has and torch has not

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


def _fx_ops(ep: torch.export.ExportedProgram) -> dict[str, int]:
    """How often each operator occurs in a torch.export graph."""
    counts = Counter(str(n.target) for n in ep.graph.nodes if n.op == "call_function")
    return {name: n for name, n in counts.most_common() if "getitem" not in name}


def custom_operators(heads: int = 2) -> dict[str, Any]:
    """Emit nodes for operators only the runtime knows, and use torch.onnx.ops.

    `heads` is the number of attention heads; the feature size is 4 per head.
    """
    seen: list[bool] = []

    class FancyRelu(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seen.append(torch.onnx.is_in_onnx_export())
            if torch.onnx.is_in_onnx_export():
                # A placeholder node for an operator that only the target
                # runtime implements. In eager mode it would return zeros;
                # dtype and shape tell the exporter what the result looks like.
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

    class SplitTwo(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if torch.onnx.is_in_onnx_export():
                # The same for an operator with several outputs: one dtype and
                # one shape per output.
                low, high = torch.onnx.ops.symbolic_multi_out(
                    "custom_domain::SplitTwo",
                    (x,),
                    {},
                    dtypes=(x.dtype, x.dtype),
                    shapes=(x.shape, x.shape),
                    version=1,
                )
                return low + high
            return x

    class Attention(nn.Module):
        def forward(self, q: torch.Tensor) -> torch.Tensor:
            # torch.onnx.ops also has real operators that mirror recent ONNX
            # ones: they compute in eager mode and export one to one.
            return torch.onnx.ops.attention(q, q, q, q_num_heads=heads, kv_num_heads=heads)[0]

    class Rope(nn.Module):
        def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
            return torch.onnx.ops.rotary_embedding(x, cos, sin)

    x = torch.randn(2, 3)
    FancyRelu()(x)  # an ordinary call: the flag is False
    fancy, _ = _export(FancyRelu(), (x,))
    split, _ = _export(SplitTwo(), (x,))
    try:
        # ONNX Runtime has no kernel for the made-up domain, so the file is
        # valid ONNX that this runtime cannot execute.
        split(x)
        run_custom = "ran"
    except Exception as err:
        run_custom = f"{type(err).__name__}: {str(err).splitlines()[0][:160]}"

    q = torch.randn(2, 5, 4 * heads)
    try:
        _export(Attention(), (q,))
        attention_default = "exported"
    except Exception as err:
        attention_default = f"{type(err).__name__}: {str(err).splitlines()[0]}"
    # The Attention operator entered ONNX with opset 23, newer than the default.
    attention, _ = _export(Attention(), (q,), opset_version=23)
    (attended,) = attention(q)

    # Rotary position embedding on (batch, heads, sequence, head size), with
    # one cos/sin row per position.
    seq, half = 5, 4
    angles = torch.arange(seq)[:, None] / 10000 ** (torch.arange(half) / half)
    cos, sin = angles.cos()[None].contiguous(), angles.sin()[None].contiguous()
    tokens = torch.randn(1, heads, seq, 2 * half)
    rope, _ = _export(Rope(), (tokens, cos, sin), opset_version=23)
    (rotated,) = rope(tokens, cos, sin)
    for program in (fancy, split, attention, rope):
        program.release()

    # The way back: in a torch.export program the ONNX-mirroring operators are
    # single nodes; this table rewrites them into ATen for non-ONNX backends.
    ep = torch.export.export(Attention(), (q,))
    aten = ep.run_decompositions(torch.onnx.ops.aten_decompositions())
    return {
        "is_in_onnx_export() seen in forward": {"eager call": seen[0], "during export": seen[1]},
        "symbolic: operators": _ops(fancy),
        "symbolic: opsets": {
            imp.domain or "ai.onnx": imp.version for imp in fancy.model_proto.opset_import
        },
        "symbolic_multi_out: outputs of the custom node": list(
            split.model_proto.graph.node[0].output
        ),
        "running the custom node in onnxruntime": run_custom,
        "ops.attention at the default opset": attention_default,
        "ops.attention at opset 23": _ops(attention),
        "attention: onnxruntime equals eager": torch.allclose(attended, Attention()(q), atol=1e-5),
        "ops.rotary_embedding at opset 23": _ops(rope),
        "rotary: onnxruntime equals eager": torch.allclose(
            rotated, Rope()(tokens, cos, sin), atol=1e-5
        ),
        "torch.onnx.ops.aten_decompositions() covers": [
            str(op) for op in torch.onnx.ops.aten_decompositions()
        ],
        "attention in torch.export, before": list(_fx_ops(ep)),
        "after run_decompositions(aten_decompositions())": list(_fx_ops(aten)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(custom_operators())
