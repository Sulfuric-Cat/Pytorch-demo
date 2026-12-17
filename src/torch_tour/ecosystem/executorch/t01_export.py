"""executorch/01 · Export, edge dialect and the `.pte` file.

ExecuTorch runs PyTorch models on phones, microcontrollers and other edge
devices with a small C++ runtime and no Python. Getting there takes three
steps on the development machine: torch.export captures the model, to_edge
converts the graph to the edge dialect (core ATen operators with dtype and
dim-order checks), and to_executorch turns every operator into an "out"
variant writing into memory planned ahead of time, then serializes the
program to a flatbuffer: the `.pte` file the device loads.

Docs: https://docs.pytorch.org/executorch/stable/export-to-executorch-api-reference.html
      https://docs.pytorch.org/executorch/stable/using-executorch-export.html
      https://docs.pytorch.org/executorch/stable/compiler-memory-planning.html
      https://docs.pytorch.org/executorch/stable/ir-exir.html
"""

from __future__ import annotations

import contextlib
import io
import logging
import tempfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch import nn

from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo


@contextlib.contextmanager
def _quiet_loggers(*names: str) -> Iterator[None]:
    """Raise some loggers to ERROR for the duration of a block, then restore them."""
    loggers = [logging.getLogger(name) for name in names]
    levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        for logger, level in zip(loggers, levels, strict=True):
            logger.setLevel(level)


def import_quietly(name: str) -> Any:
    """`optional_import` without the log lines torchao prints when ExecuTorch imports it.

    ExecuTorch's quantization support imports torchao, which tries to load its
    CUDA-only extensions and logs a warning for each one a CPU machine cannot
    load. Only those loggers are touched, and only during the import.
    """
    with _quiet_loggers("torchao", "torch.utils._pytree"):
        return optional_import(name)


exir = import_quietly("executorch.exir")
exir_passes = import_quietly("executorch.exir.passes")
memory_planning = import_quietly("executorch.exir.memory_planning")

_API = "https://docs.pytorch.org/executorch/stable/export-to-executorch-api-reference.html"
_MEM = "https://docs.pytorch.org/executorch/stable/compiler-memory-planning.html"

TOPIC = Topic(
    id="executorch/01",
    title="Export, edge dialect and the `.pte` file",
    summary=(
        "From torch.export to a .pte file: to_edge and the edge dialect, EdgeProgramManager, "
        "to_executorch and ExecutorchProgramManager, the serialized buffer and what it holds "
        "(operators, instructions, constants), memory planning with the greedy and naive "
        "algorithms, several methods in one program, and to_edge_transform_and_lower."
    ),
    requires=("lib:executorch",),
    apis=(
        Api("executorch.exir.to_edge"),
        Api("executorch.exir.EdgeProgramManager"),
        Api("executorch.exir.EdgeProgramManager.exported_program"),
        Api("executorch.exir.EdgeProgramManager.methods"),
        Api("executorch.exir.EdgeProgramManager.config_methods"),
        Api("executorch.exir.ExecutorchProgramManager"),
        Api("executorch.exir.ExecutorchProgramManager.buffer"),
        Api("executorch.exir.ExecutorchProgramManager.methods"),
        Api("executorch.exir.ExecutorchProgramManager.config_methods"),
        Api("executorch.exir.ExecutorchProgramManager.exported_program"),
        Api("executorch.exir.ExecutorchProgramManager.dump_executorch_program"),
        Api("executorch.exir.to_edge_transform_and_lower"),
        Api("executorch.exir.EdgeCompileConfig", url=_API),
        Api("executorch.exir.ExecutorchBackendConfig", url=_API),
        Api("executorch.exir.passes.MemoryPlanningPass", url=_MEM),
        Api("executorch.exir.memory_planning.greedy", url=_MEM),
        Api("executorch.exir.memory_planning.naive", url=_MEM),
        Api("executorch.exir.memory_planning.MemoryPlanningAlgorithmSuite", url=_MEM),
    ),
    docs=(
        _API,
        "https://docs.pytorch.org/executorch/stable/using-executorch-export.html",
        _MEM,
        "https://docs.pytorch.org/executorch/stable/ir-exir.html",
        "https://docs.pytorch.org/executorch/stable/pte-file-format.html",
    ),
)


class SmallConvNet(nn.Module):
    """Convolution, ReLU, pooling and a linear head: a typical tiny edge model."""

    def __init__(self, channels: int = 4, classes: int = 3) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, channels, 3, padding=1)
        self.head = nn.Linear(channels, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.relu(self.conv(x)).mean((2, 3)))


class ResidualMLP(nn.Module):
    """Three Linears with a skip connection: tensors with overlapping lifetimes."""

    def __init__(self, width: int = 64) -> None:
        super().__init__()
        self.a = nn.Linear(16, width)
        self.b = nn.Linear(width, width)
        self.c = nn.Linear(width, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.a(x))
        g = torch.relu(self.b(h))
        return self.c(g + h).softmax(-1)


def _target(target: Any) -> str:
    text = str(getattr(target, "__name__", target))
    for prefix in ("aten.", "executorch_exir_dialects_edge__ops_"):
        text = text.replace(prefix, "")
    return text


def graph_rows(gm: torch.fx.GraphModule) -> list[dict[str, Any]]:
    """Nodes as plain rows, for viz.compiler.fx_mermaid."""
    rows = []
    for node in gm.graph.nodes:
        value = node.meta.get("val")
        shape = "×".join(str(d) for d in value.shape) if isinstance(value, torch.Tensor) else ""
        rows.append(
            {
                "name": node.name,
                "op": node.op,
                "target": _target(node.target) if node.op == "call_function" else node.target,
                "inputs": [arg.name for arg in node.all_input_nodes],
                "shape": shape,
            }
        )
    return rows


def op_name(target: Any) -> str:
    """A short operator name: 'aten.addmm.default' rather than the full edge schema."""
    text = str(target)
    if text.startswith("<EdgeOpOverload: "):
        # Edge operators print their whole schema after the name.
        return text[len("<EdgeOpOverload: ") :].split(">")[0]
    if text.startswith("<built-in"):
        return target.__name__
    if text.startswith("<function"):
        return f"{target.__module__.rsplit('.', 1)[-1]}.{target.__name__}"
    return text


def op_counts(gm: torch.fx.GraphModule) -> dict[str, int]:
    counts = Counter(op_name(n.target) for n in gm.graph.nodes if n.op == "call_function")
    return dict(counts.most_common())


@demo("to_edge: the edge dialect")
def edge_program(model: str = "conv net") -> dict[str, Any]:
    """Export a model, convert it to the edge dialect, and compare the operators."""
    torch.manual_seed(0)
    module, x = (
        (SmallConvNet().eval(), torch.randn(2, 1, 8, 8))
        if model == "conv net"
        else (ResidualMLP().eval(), torch.randn(4, 16))
    )
    exported = torch.export.export(module, (x,))
    # constant_methods become extra entries of the program: values a runtime
    # can query (labels, input sizes) without running the model.
    edge = exir.to_edge(
        exported,
        constant_methods={"num_classes": 3, "input_size": list(x.shape)},
        # IR validity checks are on by default: an operator outside the core
        # ATen set (and not explicitly allowed) is rejected here, not on device.
        compile_config=exir.EdgeCompileConfig(_check_ir_validity=True),
    )
    program = edge.exported_program()
    return {
        "type": type(edge).__name__,
        "rows": graph_rows(program.graph_module),
        "operators": {
            "torch.export (ATen)": op_counts(exported.graph_module),
            "to_edge (edge dialect)": op_counts(program.graph_module),
        },
        "facts": {
            "is an EdgeProgramManager": isinstance(edge, exir.EdgeProgramManager),
            "methods": sorted(edge.methods),
            "config_methods": sorted(edge.config_methods),
            # Edge operators are the core ATen operators wrapped with extra
            # dtype checks; views become explicit copies (permute_copy), since
            # the portable runtime has no aliasing tensors.
            "an edge operator": str(
                next(n.target for n in program.graph.nodes if n.op == "call_function")
            ),
            "outputs equal": bool(torch.allclose(program.module()(x), module(x), atol=1e-6)),
        },
    }


def _value_kinds(plan: Any) -> dict[str, int]:
    return dict(Counter(type(v.val).__name__ for v in plan.values).most_common())


@demo("to_executorch: the program and the .pte bytes")
def pte_file(batch: int = 2) -> dict[str, Any]:
    """Lower to ExecuTorch, save the .pte, and look inside the serialized program."""
    torch.manual_seed(0)
    module = SmallConvNet().eval()
    x = torch.randn(batch, 1, 8, 8)
    manager = exir.to_edge(torch.export.export(module, (x,))).to_executorch()
    program = manager.executorch_program
    plan = program.execution_plan[0]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.pte"
        # The buffer property is the complete file; write_to_file streams the same bytes.
        path.write_bytes(manager.buffer)
        size = path.stat().st_size
        head = path.read_bytes()[:8]
    dump = io.StringIO()
    with contextlib.redirect_stdout(dump):
        # Prints each instruction with its arguments; verbose=True also prints
        # the full flatbuffer, which is long.
        manager.dump_executorch_program(verbose=False)
    instructions = [
        {
            "#": i,
            "operator": f"{plan.operators[ins.instr_args.op_index].name}."
            f"{plan.operators[ins.instr_args.op_index].overload}",
            "argument value ids": list(ins.instr_args.args),
        }
        for i, ins in enumerate(plan.chains[0].instructions)
        if hasattr(ins.instr_args, "op_index")
    ]
    return {
        "instructions": instructions,
        "code": manager.exported_program().graph_module.code,
        "dump": _strip_ansi(dump.getvalue()),
        "facts": {
            "is an ExecutorchProgramManager": isinstance(manager, exir.ExecutorchProgramManager),
            "file size (bytes)": size,
            # Bytes 4-7 hold the file identifier; the runtime checks it first.
            "file identifier": head[4:8].decode("ascii", "replace"),
            "methods": sorted(manager.methods),
            "config_methods": sorted(manager.config_methods),
            "operators the runtime must provide": [
                f"{o.name}.{o.overload}" for o in plan.operators
            ],
            "values in the method (by kind)": _value_kinds(plan),
            # Constant tensors point into the stored data (data_buffer_idx > 0);
            # planned ones point into the memory arena instead.
            "constant tensors (weights)": sum(
                1
                for v in plan.values
                if type(v.val).__name__ == "Tensor" and v.val.data_buffer_idx > 0
            ),
            "planned memory arenas (bytes)": list(plan.non_const_buffer_sizes),
            "delegates": len(plan.delegates),
        },
    }


def _strip_ansi(text: str) -> str:
    import re

    return re.sub(r"\x1b\[[0-9;]*m", "", text)


ALGORITHMS = ("greedy", "naive")


@demo("Memory planning: one arena, reused")
def memory_plan(algorithm: str = "greedy", width: int = 64, batch: int = 4) -> dict[str, Any]:
    """Where each intermediate tensor lives in the planned arena, and for how long.

    ExecuTorch decides every tensor's memory offset at export time, so the
    runtime allocates nothing while it runs. The greedy algorithm lets tensors
    whose lifetimes do not overlap share bytes; the naive one never shares.
    """
    if algorithm not in ALGORITHMS:
        raise ValueError(f"choose one of {ALGORITHMS}")
    torch.manual_seed(0)
    module = ResidualMLP(width).eval()
    x = torch.randn(batch, 16)
    algo = getattr(memory_planning, algorithm)
    config = exir.ExecutorchBackendConfig(
        memory_planning_pass=exir_passes.MemoryPlanningPass(
            memory_planning_algo=memory_planning.MemoryPlanningAlgorithmSuite(algo_list=[algo])
        )
    )
    manager = exir.to_edge(torch.export.export(module, (x,))).to_executorch(config)
    tensors = []
    for node in manager.exported_program().graph_module.graph.nodes:
        spec = node.meta.get("spec")
        # memory.alloc nodes share their spec with the operator that writes
        # into them; listing the operator is enough.
        if node.name.startswith("alloc") or isinstance(spec, list | tuple) or spec is None:
            continue
        if getattr(spec, "mem_id", None) is None or spec.const:
            continue
        tensors.append(
            {
                "tensor": node.name.replace("aten_", ""),
                "offset": int(spec.mem_offset),
                "bytes": int(spec.allocated_memory),
                "first use": int(spec.lifetime[0]),
                "last use": int(spec.lifetime[1]),
            }
        )
    arena = list(manager.executorch_program.execution_plan[0].non_const_buffer_sizes)
    return {
        "tensors": tensors,
        "facts": {
            "arena sizes (bytes)": arena,
            "sum of all tensor sizes (bytes)": sum(t["bytes"] for t in tensors),
            "planned arena (bytes)": max(arena),
        },
    }


class _Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(16, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.proj(x))


@demo("Several methods in one program; to_edge_transform_and_lower", slow=True)
def multi_method() -> dict[str, Any]:
    """Put two exported programs in one .pte, and compare the two entry points."""
    torch.manual_seed(0)
    model = ResidualMLP().eval()
    encoder = _Encoder().eval()
    x = torch.randn(4, 16)
    programs = {
        "forward": torch.export.export(model, (x,)),
        "encode": torch.export.export(encoder, (x,)),
    }
    # A dict of programs becomes a dict of methods: each keeps its own graph,
    # and all of them are serialized into one file.
    edge = exir.to_edge(programs)
    # to_edge_transform_and_lower is the entry point backends use: it can run
    # graph transforms and partitioners (executorch/02). Without them, the
    # operator counts below show whether it ends where to_edge does.
    lowered = exir.to_edge_transform_and_lower(programs)
    edge_ops = op_counts(edge.exported_program("forward").graph_module)
    lowered_ops = {
        name: op_counts(lowered.exported_program(name).graph_module) for name in programs
    }
    # to_executorch rewrites the graphs of the manager it is called on (out
    # variants, memory planning), so the counts above are taken first.
    manager = lowered.to_executorch()
    return {
        "facts": {
            "to_edge methods": sorted(edge.methods),
            "to_edge_transform_and_lower methods": sorted(lowered.methods),
            "type": type(lowered).__name__,
            "same operators for forward": edge_ops == lowered_ops["forward"],
            ".pte methods": sorted(manager.methods),
            ".pte size (bytes)": len(manager.buffer),
        },
        "operators per method": lowered_ops,
    }
