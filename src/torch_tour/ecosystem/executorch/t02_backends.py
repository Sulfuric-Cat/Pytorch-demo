"""executorch/02 · Backends and delegation.

The portable runtime runs every operator with plain C++ kernels. A backend
(XNNPACK for CPUs, Core ML and MPS for Apple chips, QNN for Qualcomm NPUs,
Vulkan for GPUs, ...) takes over the parts of the graph it supports: a
partitioner picks those subgraphs, the backend compiles each into an opaque
blob, and the graph calls the blob through `executorch_call_delegate`.
Whatever the backend cannot handle stays in the portable runtime.

Docs: https://docs.pytorch.org/executorch/stable/backends-overview.html
      https://docs.pytorch.org/executorch/stable/backends-xnnpack.html
      https://docs.pytorch.org/executorch/stable/compiler-delegate-and-partitioner.html
      https://docs.pytorch.org/executorch/stable/export-to-executorch-api-reference.html
"""

from __future__ import annotations

import importlib.util
import time
import warnings
from collections import Counter
from typing import Any

import torch
from torch import nn

from torch_tour.ecosystem.executorch.t01_export import (
    _quiet_loggers,
    graph_rows,
    import_quietly,
    op_counts,
    op_name,
)
from torch_tour.registry import Api, Topic, demo

exir = import_quietly("executorch.exir")
backend_api = import_quietly("executorch.exir.backend.backend_api")
xnnpack = import_quietly("executorch.backends.xnnpack.partition.xnnpack_partitioner")
runtime = import_quietly("executorch.runtime")

_DOCS = "https://docs.pytorch.org/executorch/stable"

TOPIC = Topic(
    id="executorch/02",
    title="Backends and delegation",
    summary=(
        "Lowering with the XnnpackPartitioner: which nodes are delegated, the "
        "LoweredBackendModule that replaces them, the to_backend entry points, portable "
        "versus delegated size and latency, and the other backends with what they need."
    ),
    requires=("lib:executorch",),
    apis=(
        Api(
            "executorch.backends.xnnpack.partition.xnnpack_partitioner.XnnpackPartitioner",
            url=f"{_DOCS}/backends-xnnpack.html",
        ),
        Api("executorch.exir.to_edge_transform_and_lower"),
        Api(
            "executorch.exir.EdgeProgramManager.to_backend",
            url=f"{_DOCS}/export-to-executorch-api-reference.html",
        ),
        Api("executorch.exir.backend.backend_api.to_backend"),
        Api("executorch.exir.backend.backend_api.LoweredBackendModule"),
        Api("executorch.exir.backend.backend_api.LoweredBackendModule.backend_id"),
        Api("executorch.exir.backend.backend_api.LoweredBackendModule.processed_bytes"),
        Api("executorch.exir.backend.backend_api.LoweredBackendModule.compile_specs"),
        Api("executorch.exir.backend.backend_api.LoweredBackendModule.original_module"),
        Api("executorch.exir.backend.backend_api.LoweredBackendModule.buffer"),
        Api(
            "executorch.runtime.BackendRegistry",
            url=f"{_DOCS}/runtime-python-api-reference.html",
        ),
    ),
    docs=(
        f"{_DOCS}/backends-overview.html",
        f"{_DOCS}/backends-xnnpack.html",
        f"{_DOCS}/compiler-delegate-and-partitioner.html",
    ),
)


class MixedNet(nn.Module):
    """A conv net that ends in cumsum, an operator XNNPACK does not implement."""

    def __init__(self, channels: int = 8, with_cumsum: bool = True) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, channels, 3, padding=1)
        self.fc = nn.Linear(channels, 4)
        self.with_cumsum = with_cumsum

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.conv(x)).mean((2, 3))
        out = torch.softmax(self.fc(h), -1)
        # A Python flag is read once during export, so it simply decides
        # whether cumsum is in the graph.
        return out.cumsum(-1) if self.with_cumsum else out


def delegates(gm: torch.fx.GraphModule) -> dict[str, dict[str, Any]]:
    """Each LoweredBackendModule of a lowered graph and what it was made from."""
    found = {}
    for name, child in gm.named_children():
        if isinstance(child, backend_api.LoweredBackendModule):
            original = child.original_module
            found[name] = {
                "backend_id": child.backend_id,
                "processed bytes": len(child.processed_bytes),
                "compile_specs": [str(spec.key) for spec in child.compile_specs],
                "original operators": [
                    op_name(n.target) for n in original.graph.nodes if n.op == "call_function"
                ],
            }
    return found


@demo("The XNNPACK partitioner: what gets delegated", slow=True)
def partition(channels: int = 8, with_cumsum: bool = True) -> dict[str, Any]:
    """Lower a model with XnnpackPartitioner and see which parts XNNPACK took."""
    torch.manual_seed(0)
    model = MixedNet(channels, with_cumsum).eval()
    x = torch.randn(2, 1, 8, 8)
    with warnings.catch_warnings():
        # The XNNPACK lowering runs a deprecated pass internally and warns.
        warnings.simplefilter("ignore")
        lowered = exir.to_edge_transform_and_lower(
            torch.export.export(model, (x,)), partitioner=[xnnpack.XnnpackPartitioner()]
        )
    gm = lowered.exported_program().graph_module
    found = delegates(gm)
    portable = {
        op: n
        for op, n in op_counts(gm).items()
        # getitem only unpacks a delegate's outputs; it is not a kernel.
        if "executorch_call_delegate" not in op and op != "getitem"
    }
    return {
        "rows": graph_rows(gm),
        "delegates": found,
        "facts": {
            "delegated subgraphs": len(found),
            "operators inside delegates": sum(len(d["original operators"]) for d in found.values()),
            "operators left to the portable runtime": portable,
            "outputs equal eager": bool(
                torch.allclose(lowered.exported_program().module()(x), model(x), atol=1e-5)
            ),
        },
    }


@demo("to_backend: the lower-level entry points", slow=True)
def to_backend_paths() -> dict[str, Any]:
    """Three ways to reach a backend, from most to least automatic.

    to_edge_transform_and_lower (previous demo) is the recommended one; the
    to_backend calls below are what it builds on.
    """
    torch.manual_seed(0)
    model = MixedNet().eval()
    x = torch.randn(2, 1, 8, 8)
    messages: list[str] = []
    with (
        warnings.catch_warnings(),
        _quiet_loggers("executorch.backends.xnnpack.partition.xnnpack_partitioner"),
    ):
        warnings.simplefilter("ignore")
        # 1. EdgeProgramManager.to_backend with a partitioner: same result as
        #    to_edge_transform_and_lower, but after to_edge has already
        #    decomposed everything (XNNPACK logs that this path is deprecated).
        edge = exir.to_edge(torch.export.export(model, (x,))).to_backend(
            xnnpack.XnnpackPartitioner()
        )
        messages.append("EdgeProgramManager.to_backend: XNNPACK logs a deprecation warning")
        # 2. The to_backend function on an ExportedProgram plus a partitioner
        #    returns a new ExportedProgram with delegate calls inside.
        program = exir.to_edge(torch.export.export(model, (x,))).exported_program()
        partitioned = backend_api.to_backend(program, xnnpack.XnnpackPartitioner())
        # 3. to_backend with a backend id lowers a whole graph, with no
        #    partitioner: every operator must be supported, or it fails.
        mlp = nn.Sequential(nn.Linear(8, 4), nn.ReLU()).eval()
        whole = backend_api.to_backend(
            "XnnpackBackend",
            exir.to_edge(torch.export.export(mlp, (torch.randn(2, 8),))).exported_program(),
            [],
        )
        # buffer() serializes the lowered module as a standalone program.
        whole_buffer = len(whole.buffer())
    return {
        "EdgeProgramManager.to_backend": sorted(delegates(edge.exported_program().graph_module)),
        "to_backend(program, partitioner)": {
            "returns": type(partitioned).__name__,
            "delegates": sorted(delegates(partitioned.graph_module)),
        },
        "to_backend('XnnpackBackend', program, compile_specs)": {
            "returns": type(whole).__name__,
            "backend_id": whole.backend_id,
            "processed_bytes": len(whole.processed_bytes),
            "buffer() bytes": whole_buffer,
            "original operators": dict(
                Counter(
                    op_name(n.target)
                    for n in whole.original_module.graph.nodes
                    if n.op == "call_function"
                )
            ),
        },
        "notes": messages,
    }


@demo("Portable against XNNPACK: size and latency", slow=True, fast={"repeats": 3})
def portable_vs_delegated(
    channels: int = 16, size: int = 32, repeats: int = 20
) -> list[dict[str, Any]]:
    """Run the same model eagerly, as a portable .pte and as an XNNPACK .pte."""
    torch.manual_seed(0)
    model = MixedNet(channels, with_cumsum=False).eval()
    x = torch.randn(8, 1, size, size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        portable = exir.to_edge(torch.export.export(model, (x,))).to_executorch()
        delegated = exir.to_edge_transform_and_lower(
            torch.export.export(model, (x,)), partitioner=[xnnpack.XnnpackPartitioner()]
        ).to_executorch()
    rt = runtime.Runtime.get()

    def time_ms(fn: Any) -> float:
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            times.append(time.perf_counter() - start)
        times.sort()
        return times[len(times) // 2] * 1e3

    with torch.no_grad():
        expected = model(x)
        rows = [
            {
                "variant": "eager PyTorch",
                ".pte bytes": None,
                "median ms": time_ms(lambda: model(x)),
                "max |diff|": 0.0,
            }
        ]
    for label, manager in (("portable .pte", portable), ("XNNPACK .pte", delegated)):
        method = rt.load_program(manager.buffer).load_method("forward")
        out = method.execute([x])[0]
        rows.append(
            {
                "variant": label,
                ".pte bytes": len(manager.buffer),
                # Reported only: a shared machine makes timings noisy.
                "median ms": time_ms(lambda m=method: m.execute([x])),
                "max |diff|": float((out - expected).abs().max()),
            }
        )
    return rows


# Backends in this ExecuTorch release besides XNNPACK, with what each needs.
# The runtime name is the class name of the backend's BackendDetails, which is
# what a runtime built with that backend registers; "" where there is none.
OTHER_BACKENDS = (
    ("Core ML", "executorch.backends.apple.coreml", "CoreMLBackend", "macOS or iOS; coremltools"),
    ("Metal", "executorch.backends.apple.metal", "MetalBackend",
     "Apple GPU; builds on AOTInductor"),
    ("MLX", "executorch.backends.mlx", "MLXBackend", "Apple silicon; MLX"),
    ("Vulkan", "executorch.backends.vulkan", "VulkanBackend", "a GPU with Vulkan drivers (Android)"),
    ("WebGPU", "executorch.backends.webgpu", "", "a WebGPU runtime"),
    ("Qualcomm AI Engine (QNN)", "executorch.backends.qualcomm", "QnnBackend",
     "Qualcomm QNN SDK; Snapdragon device"),
    ("MediaTek", "executorch.backends.mediatek", "NeuropilotBackend",
     "MediaTek NeuroPilot SDK; Dimensity device"),
    ("Arm Ethos-U", "executorch.backends.arm", "EthosUBackend",
     "Arm toolchain (Vela, TOSA); Ethos-U NPU"),
    ("Arm VGF", "executorch.backends.arm", "VgfBackend", "Vulkan ML extensions (Arm)"),
    ("NXP eIQ Neutron", "executorch.backends.nxp", "NeutronBackend", "NXP eIQ Neutron SDK; NXP SoC"),
    ("OpenVINO", "executorch.backends.openvino", "OpenvinoBackend",
     "OpenVINO toolkit; Intel CPU, GPU or NPU"),
    ("CUDA", "executorch.backends.cuda", "CudaBackend", "NVIDIA GPU; builds on AOTInductor"),
    ("Samsung Exynos", "executorch.backends.samsung", "EnnBackend", "Samsung ENN SDK; Exynos device"),
    ("Cadence", "executorch.backends.cadence", "", "Cadence DSP toolchain"),
)  # fmt: skip


@demo("Other backends and what they need")
def other_backends() -> list[dict[str, Any]]:
    """Which backends ship in the package, and which this Python runtime can run.

    Lowering for a backend usually needs its vendor SDK on the development
    machine, and running needs the device and a runtime built with it.
    """
    # The runtime's backend_registry (a BackendRegistry) lists the backends
    # compiled into this Python runtime; others can be lowered for but not run.
    registry = runtime.Runtime.get().backend_registry
    assert isinstance(registry, runtime.BackendRegistry)
    registered = set(registry.registered_backend_names)
    rows = []
    for name, package, runtime_name, needs in OTHER_BACKENDS:
        try:
            present = importlib.util.find_spec(package) is not None
        except (ImportError, ValueError):
            present = False
        rows.append(
            {
                "backend": name,
                "Python package in this install": present,
                "registered in this Python runtime": bool(runtime_name)
                and runtime_name in registered,
                "needs": needs,
                "here": "skipped: needs the hardware or SDK listed",
            }
        )
    rows.append(
        {
            "backend": "XNNPACK",
            "Python package in this install": True,
            "registered in this Python runtime": "XnnpackBackend" in registered,
            "needs": "any Arm or x86 CPU",
            "here": "used in this topic",
        }
    )
    return rows
