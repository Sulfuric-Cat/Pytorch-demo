"""executorch/04 · Quantization for edge devices.

Edge hardware is where int8 pays most: a quarter of the memory traffic and
integer units that are faster and use less energy. ExecuTorch quantizes with
torchao's PT2E flow (torchao/04) and a backend-specific Quantizer, here
XNNPACK's: it knows which patterns XNNPACK has int8 kernels for (conv + relu,
linear, add, ...) and annotates exactly those. After convert, lowering to
XNNPACK turns each dq → op → q pattern into one integer kernel.

Docs: https://docs.pytorch.org/executorch/stable/backends-xnnpack.html
      https://docs.pytorch.org/executorch/stable/quantization-overview.html
      https://docs.pytorch.org/ao/stable/pt2e_quantization/index.html
"""

from __future__ import annotations

import time
import warnings
from collections import Counter
from typing import Any

import torch
from torch import nn

from torch_tour.ecosystem.executorch.t01_export import import_quietly, op_name

# The trained classifier of the torchao topics; this topic needs torchao anyway.
from torch_tour.ecosystem.torchao import t01_quantize as shared
from torch_tour.registry import Api, Topic, demo

exir = import_quietly("executorch.exir")
runtime = import_quietly("executorch.runtime")
xnnpack = import_quietly("executorch.backends.xnnpack.partition.xnnpack_partitioner")
xq = import_quietly("executorch.backends.xnnpack.quantizer.xnnpack_quantizer")
qpt2e = import_quietly("torchao.quantization.pt2e.quantize_pt2e")

_XNN = "https://docs.pytorch.org/executorch/stable/backends-xnnpack.html"
_Q = "https://docs.pytorch.org/executorch/stable/quantization-overview.html"

TOPIC = Topic(
    id="executorch/04",
    title="Quantization for edge devices",
    summary=(
        "XNNPACKQuantizer and its quantization configs (per-tensor, per-channel, dynamic), "
        "choosing what to quantize by module name, type or operator, the torchao PT2E flow "
        "lowered to XNNPACK, and float versus int8 .pte files compared on size, accuracy "
        "and latency."
    ),
    requires=("lib:executorch", "lib:torchao"),
    apis=(
        Api("executorch.backends.xnnpack.quantizer.xnnpack_quantizer.XNNPACKQuantizer", url=_XNN),
        Api(
            "executorch.backends.xnnpack.quantizer.xnnpack_quantizer."
            "get_symmetric_quantization_config",
            url=_XNN,
        ),
        Api(
            "executorch.backends.xnnpack.quantizer.xnnpack_quantizer.XNNPACKQuantizer.set_global",
            url=_XNN,
        ),
        Api(
            "executorch.backends.xnnpack.quantizer.xnnpack_quantizer.XNNPACKQuantizer."
            "set_module_name",
            url=_XNN,
        ),
        Api(
            "executorch.backends.xnnpack.quantizer.xnnpack_quantizer.XNNPACKQuantizer."
            "set_module_type",
            url=_XNN,
        ),
        Api(
            "executorch.backends.xnnpack.quantizer.xnnpack_quantizer.XNNPACKQuantizer."
            "set_operator_type",
            url=_XNN,
        ),
        Api(
            "executorch.backends.xnnpack.quantizer.xnnpack_quantizer.XNNPACKQuantizer."
            "get_supported_operators",
            url=_XNN,
        ),
        Api(
            "torchao.quantization.pt2e.quantize_pt2e.prepare_pt2e",
            url="https://docs.pytorch.org/ao/stable/pt2e_quantization/index.html",
        ),
        Api(
            "torchao.quantization.pt2e.quantize_pt2e.convert_pt2e",
            url="https://docs.pytorch.org/ao/stable/pt2e_quantization/index.html",
        ),
        Api("executorch.exir.to_edge_transform_and_lower"),
    ),
    docs=(_XNN, _Q, "https://docs.pytorch.org/ao/stable/pt2e_quantization/index.html"),
)

SCHEMES = ("per-tensor static", "per-channel static", "per-channel dynamic")


def config_for(scheme: str) -> Any:
    """The XNNPACK quantization config behind each scheme name."""
    if scheme not in SCHEMES:
        raise ValueError(f"choose one of {SCHEMES}")
    return xq.get_symmetric_quantization_config(
        # Per-channel: one weight scale per output channel (better accuracy,
        # same speed on XNNPACK). Dynamic: activation scales are computed at
        # run time from each input, so no calibration data is needed.
        is_per_channel=scheme != "per-tensor static",
        is_dynamic=scheme == "per-channel dynamic",
    )


def _spec(spec: Any) -> str:
    if spec is None:
        return "none (stays float)"
    # The constructor is a partial (observer class plus arguments); unwrap it
    # to name the class.
    ctor = spec.observer_or_fake_quant_ctr
    while hasattr(ctor, "func") or hasattr(ctor, "p"):
        ctor = getattr(ctor, "func", None) or ctor.p
    observer = ctor
    kind = "dynamic" if spec.is_dynamic else "static"
    return f"{spec.dtype} {spec.qscheme} [{spec.quant_min}, {spec.quant_max}], {kind}, {getattr(observer, '__name__', observer)}"


def _quantize(model: nn.Module, quantizer: Any, calibration: torch.Tensor) -> torch.fx.GraphModule:
    with warnings.catch_warnings():
        # prepare_pt2e still goes through deprecated torch.ao internals and warns.
        warnings.simplefilter("ignore")
        prepared = qpt2e.prepare_pt2e(
            torch.export.export(model, (calibration[:8],)).module(), quantizer
        )
        with torch.no_grad():
            prepared(calibration)
        return qpt2e.convert_pt2e(prepared)


def _qdq(gm: torch.fx.GraphModule) -> dict[str, int]:
    counts = Counter(
        op_name(n.target).split(".")[1]
        for n in gm.graph.nodes
        if n.op == "call_function" and "quantize" in str(n.target)
    )
    return dict(counts)


@demo("XNNPACKQuantizer: configs and what they annotate", slow=True)
def quantizer_configs() -> dict[str, Any]:
    """The three standard configs, and three ways to restrict where they apply."""
    x, _ = shared.test_set()
    # A small calibration set keeps four prepare/convert rounds quick.
    calibration = x[:64]
    specs = []
    for scheme in SCHEMES:
        config = config_for(scheme)
        specs.append(
            {
                "scheme": scheme,
                "input activation": _spec(config.input_activation),
                "weight": _spec(config.weight),
                "output activation": _spec(config.output_activation),
            }
        )
    supported = xq.XNNPACKQuantizer().get_supported_operators()
    static = config_for("per-channel static")
    choices = {
        # Everything the quantizer knows how to quantize.
        "set_global": xq.XNNPACKQuantizer().set_global(static),
        # Only the module with this fully qualified name. (Passing None to
        # exclude a module is not supported by XNNPACKQuantizer in 1.6.)
        "set_module_name('fc1') only": xq.XNNPACKQuantizer().set_module_name("fc1", static),
        # Only calls of one operator, wherever they come from. The type hint
        # says OpOverloadPacket (aten.linear), but only the overload
        # (aten.linear.default) matches the graph's nodes in 1.6.
        "set_operator_type(aten.linear.default) only": xq.XNNPACKQuantizer().set_operator_type(
            torch.ops.aten.linear.default, static
        ),
        # Only modules of one type.
        "set_module_type(nn.Linear) only": xq.XNNPACKQuantizer().set_module_type(nn.Linear, static),
    }
    annotated = {
        name: _qdq(_quantize(shared.trained_classifier(), quantizer, calibration))
        for name, quantizer in choices.items()
    }
    return {
        "configs": specs,
        "q/dq nodes after convert": annotated,
        "supported patterns": len(supported),
        "first supported pattern": [
            getattr(op, "__name__", str(op)) for op in supported[0].operators[0]
        ],
    }


def _accuracy(method: Any, x: torch.Tensor, y: torch.Tensor) -> float:
    # The program was exported for a fixed batch of 8 rows, so the test set
    # runs through it in slices of that size.
    correct = 0
    for start in range(0, len(x) - len(x) % 8, 8):
        out = method.execute([x[start : start + 8]])[0]
        correct += int((out.argmax(-1) == y[start : start + 8]).sum())
    return correct / (len(x) - len(x) % 8)


@demo("Float against int8 .pte: size, accuracy, latency", slow=True, fast={"repeats": 2})
def float_vs_quantized(
    scheme: str = "per-channel static", repeats: int = 30
) -> list[dict[str, Any]]:
    """Lower the trained classifier to XNNPACK twice, float and quantized, and measure."""
    x, y = shared.test_set()
    model = shared.trained_classifier()
    batch = x[:8]
    quantized = _quantize(
        shared.trained_classifier(), xq.XNNPACKQuantizer().set_global(config_for(scheme)), x[:256]
    )
    rt = runtime.Runtime.get()
    rows = []
    for label, module in (("float32", model), (f"int8, {scheme}", quantized)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            edge = exir.to_edge_transform_and_lower(
                torch.export.export(module, (batch,)), partitioner=[xnnpack.XnnpackPartitioner()]
            )
        gm = edge.exported_program().graph_module
        outside = sorted(
            {op_name(n.target) for n in gm.graph.nodes if n.op == "call_function"}
            - {"executorch_call_delegate", "getitem"}
        )
        manager = edge.to_executorch()
        method = rt.load_program(manager.buffer).load_method("forward")
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            method.execute([batch])
            times.append(time.perf_counter() - start)
        times.sort()
        rows.append(
            {
                "model": label,
                ".pte kB": len(manager.buffer) / 1e3,
                "accuracy": _accuracy(method, x, y),
                "median ms (batch 8)": times[len(times) // 2] * 1e3,
                # Operators that did not end up inside XNNPACK. Empty means the
                # whole model, quantize and dequantize included, is delegated.
                "outside the delegate": ", ".join(
                    o.split(".")[-2] if "." in o else o for o in outside
                )
                or "nothing",
            }
        )
    return rows
