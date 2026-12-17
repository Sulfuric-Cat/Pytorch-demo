"""executorch/05 · Developer tools.

A model on a device is hard to debug: no Python, no debugger, often no
console. ExecuTorch's developer tools split the work. At export time an
ETRecord keeps the graphs and the mapping from runtime instructions back to
graph nodes. At run time the runtime can record an ETDump: timings of every
operator and delegate call, and optionally every intermediate output. The
Inspector joins the two on the development machine. A BundledProgram packs
test inputs and expected outputs into the program, so the device can check
itself.

Docs: https://docs.pytorch.org/executorch/stable/devtools-overview.html
      https://docs.pytorch.org/executorch/stable/etrecord.html
      https://docs.pytorch.org/executorch/stable/etdump.html
      https://docs.pytorch.org/executorch/stable/model-inspector.html
      https://docs.pytorch.org/executorch/stable/bundled-io.html
"""

from __future__ import annotations

import copy
import io
import tempfile
import warnings
from pathlib import Path
from typing import Any

import torch
from torch import nn

from torch_tour.ecosystem.executorch.t01_export import import_quietly
from torch_tour.env import Unavailable
from torch_tour.registry import Api, Topic, demo

exir = import_quietly("executorch.exir")
runtime = import_quietly("executorch.runtime")
devtools = import_quietly("executorch.devtools")
etrecord_module = import_quietly("executorch.devtools.etrecord._etrecord")
inspector_module = import_quietly("executorch.devtools.inspector")
bundled_config = import_quietly("executorch.devtools.bundled_program.config")
bundled_serialize = import_quietly("executorch.devtools.bundled_program.serialize")
portable_lib = import_quietly("executorch.extension.pybindings.portable_lib")
xnnpack = import_quietly("executorch.backends.xnnpack.partition.xnnpack_partitioner")

_D = "https://docs.pytorch.org/executorch/stable"

TOPIC = Topic(
    id="executorch/05",
    title="Developer tools",
    summary=(
        "ETRecord (generate, save, parse), ETDump profiling from the Python runtime, the "
        "Inspector with its events, dataframe and per-operator numeric gaps, and "
        "BundledProgram test cases verified by the runtime."
    ),
    requires=("lib:executorch",),
    apis=(
        Api("executorch.devtools.etrecord._etrecord.generate_etrecord"),
        Api("executorch.devtools.ETRecord", url=f"{_D}/etrecord.html"),
        Api("executorch.devtools.parse_etrecord", url=f"{_D}/etrecord.html"),
        Api("executorch.devtools.Inspector", url=f"{_D}/model-inspector.html"),
        Api("executorch.devtools.Inspector.to_dataframe"),
        Api("executorch.devtools.Inspector.print_data_tabular"),
        Api("executorch.devtools.Inspector.find_total_for_module"),
        Api("executorch.devtools.Inspector.get_exported_program"),
        Api("executorch.devtools.Inspector.calculate_numeric_gap"),
        Api("executorch.devtools.inspector.Event"),
        Api("executorch.devtools.inspector.EventBlock"),
        Api("executorch.devtools.BundledProgram", url=f"{_D}/bundled-io.html"),
        Api(
            "executorch.devtools.bundled_program.config.MethodTestCase", url=f"{_D}/bundled-io.html"
        ),
        Api(
            "executorch.devtools.bundled_program.config.MethodTestSuite",
            url=f"{_D}/bundled-io.html",
        ),
        Api(
            "executorch.devtools.bundled_program.serialize."
            "serialize_from_bundled_program_to_flatbuffer",
            url=f"{_D}/bundled-io.html",
        ),
        Api("executorch.runtime.Program.write_etdump_result_to_file", url=f"{_D}/etdump.html"),
    ),
    docs=(
        f"{_D}/devtools-overview.html",
        f"{_D}/etrecord.html",
        f"{_D}/etdump.html",
        f"{_D}/model-inspector.html",
        f"{_D}/bundled-io.html",
    ),
)


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, padding=1)
        self.fc = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.conv(x)).mean((2, 3))
        return torch.softmax(self.fc(h), -1)


def _example() -> tuple[nn.Module, torch.Tensor]:
    torch.manual_seed(0)
    return Net().eval(), torch.randn(2, 1, 12, 12)


def _build(xnn: bool, x: torch.Tensor, model: nn.Module) -> Any:
    """An ExecutorchProgramManager whose ETRecord was recorded along the way."""
    ep = torch.export.export(model, (x,))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if xnn:
            edge = exir.to_edge_transform_and_lower(
                ep, partitioner=[xnnpack.XnnpackPartitioner()], generate_etrecord=True
            )
        else:
            edge = exir.to_edge(ep, generate_etrecord=True)
        return edge.to_executorch()


@demo("ETRecord: what export time remembers")
def etrecord() -> dict[str, Any]:
    """Record an ETRecord two ways, save it, and parse it back."""
    model, x = _example()
    manager = _build(False, x, model)
    # Way 1: generate_etrecord=True while lowering; the manager hands it over.
    record = manager.get_etrecord()
    # Representative inputs let the Inspector rerun the graph later and
    # compare intermediate outputs (see the numeric gap demo).
    record.update_representative_inputs([(x,)])
    with tempfile.TemporaryDirectory() as folder:
        first = Path(folder) / "etrecord.bin"
        record.save(str(first))
        parsed = devtools.parse_etrecord(str(first))
        # Way 2: the standalone function, given the edge program (a copy:
        # to_executorch changes the manager it runs on) and the final program.
        ep = torch.export.export(model, (x,))
        edge = exir.to_edge(ep)
        edge_copy = copy.deepcopy(edge)
        final = edge.to_executorch()
        second = Path(folder) / "etrecord2.bin"
        etrecord_module.generate_etrecord(str(second), edge_copy, final, exported_program=ep)
        sizes = {
            "get_etrecord().save": first.stat().st_size,
            "generate_etrecord": second.stat().st_size,
        }
    return {
        "facts": {
            "type": type(parsed).__name__,
            "is an ETRecord": isinstance(parsed, devtools.ETRecord),
            "exported_program": type(parsed.exported_program).__name__,
            "edge_dialect_program": type(parsed.edge_dialect_program).__name__,
            "graph_map": sorted(parsed.graph_map or {}),
            "representative inputs saved": parsed._representative_inputs is not None,
            "file sizes (bytes)": sizes,
        },
        "edge graph": parsed.edge_dialect_program.graph_module.code,
    }


def _profile(xnn: bool, runs: int, debug: bool) -> tuple[Any, Any]:
    """Run a program with ETDump on and return an Inspector plus the ETRecord."""
    model, x = _example()
    manager = _build(xnn, x, model)
    record = manager.get_etrecord()
    record.update_representative_inputs([(x,)])
    folder = tempfile.mkdtemp()
    etdump = Path(folder) / "run.etdp"
    debug_file = Path(folder) / "debug.bin"
    # enable_etdump makes the runtime record events; a debug buffer also
    # captures intermediate outputs (needed for the numeric gap).
    program = runtime.Runtime.get().load_program(
        manager.buffer, enable_etdump=True, debug_buffer_size=(1 << 20) if debug else 0
    )
    method = program.load_method("forward")
    for _ in range(runs):
        method.execute([x])
    program.write_etdump_result_to_file(str(etdump), str(debug_file))
    if not etdump.exists():
        # The call returns without error but writes nothing when the runtime
        # was built without event tracing (seen with the Windows wheel).
        raise Unavailable(
            "This executorch runtime wrote no ETDump file, so it records no events here.",
            "The Linux wheel includes it.",
        )
    record_path = Path(folder) / "etrecord.bin"
    record.save(str(record_path))
    with warnings.catch_warnings():
        # The inspector wraps read-only buffers in tensors and warns about it.
        warnings.simplefilter("ignore")
        inspector = devtools.Inspector(
            etdump_path=str(etdump),
            etrecord=str(record_path),
            debug_buffer_path=str(debug_file) if debug else None,
            # Attach to each event the module path it came from (conv, fc).
            enable_module_hierarchy=True,
        )
    return inspector, folder


@demo("ETDump and the Inspector: where the time goes")
def profile(runs: int = 5, delegated: bool = False) -> dict[str, Any]:
    """Profile a few runs in the Python runtime and read the events back."""
    inspector, folder = _profile(delegated, runs, debug=False)
    try:
        with warnings.catch_warnings():
            # pandas warns about a deprecated argument inside the Inspector.
            warnings.simplefilter("ignore")
            frame = inspector.to_dataframe()
        rows = [
            {
                "block": r["event_block_name"],
                "event": r["event_name"],
                "avg ms": float(r["avg (ms)"]),
                "p90 ms": float(r["p90 (ms)"]),
                "runs": len(r["raw"]),
                "delegated": bool(r["is_delegated_op"]),
                "backend": r["delegate_backend_name"] or "",
                "op_types": ", ".join(r["op_types"]),
            }
            for _, r in frame.iterrows()
        ]
        # Event blocks group events: one for loading, one per execute() call
        # (merged across runs, with the raw timings kept per run).
        blocks = inspector.event_blocks
        block_types = {type(b).__name__ for b in blocks}
        first_event = next(e for b in blocks for e in b.events if b.name == "Execute")
        timeline = []
        for block in blocks:
            if block.name != "Execute":
                continue
            for event in block.events:
                # OPERATOR_CALL wraps each native_call_* event (same span plus
                # dispatch overhead), and Method::execute spans everything.
                if event.perf_data is None or event.name in ("Method::execute", "OPERATOR_CALL"):
                    continue
                for run, (start, duration) in enumerate(
                    zip(event.start_time or [], event.perf_data.raw, strict=False)
                ):
                    timeline.append(
                        {"event": event.name, "run": run, "start": start, "ms": duration}
                    )
        tabular = io.StringIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inspector.print_data_tabular(file=tabular)
        # Sums the average time of the events whose module path matches. The
        # docstring says seconds; the values are in the Inspector's target
        # time scale, milliseconds by default.
        per_module = {name: inspector.find_total_for_module(name) for name in ("conv", "fc")}
    finally:
        for path in Path(folder).iterdir():
            path.unlink()
        Path(folder).rmdir()
    return {
        "rows": rows,
        "timeline": timeline,
        "facts": {
            "event block types": sorted(block_types),
            "is an EventBlock": isinstance(blocks[0], inspector_module.EventBlock),
            "is an Event": isinstance(first_event, inspector_module.Event),
            "event blocks": [b.name for b in blocks],
            "an Event's fields": {
                "name": first_event.name,
                "op_types": first_event.op_types,
                "debug_handles": str(first_event.debug_handles),
                "is_delegated_op": first_event.is_delegated_op,
                "perf_data.avg (ms)": round(float(first_event.perf_data.avg), 4),
            },
            "graph the Inspector maps events to": type(inspector.get_exported_program()).__name__,
            "find_total_for_module (ms)": per_module,
        },
        "print_data_tabular": tabular.getvalue(),
    }


@demo("Numeric gap: runtime against export, operator by operator")
def numeric_gap(distance: str = "MSE") -> dict[str, Any]:
    """Compare each intermediate output of the runtime with the exported graph."""
    if distance not in ("MSE", "L1", "SNR"):
        raise ValueError("distance must be MSE, L1 or SNR")
    # One run is enough: the debug buffer stores the intermediate outputs of
    # a run, and the Inspector reruns the exported graph on the ETRecord's
    # representative inputs to get the reference values.
    inspector, folder = _profile(False, 1, debug=True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            frame = inspector.calculate_numeric_gap(distance)
    finally:
        for path in Path(folder).iterdir():
            path.unlink()
        Path(folder).rmdir()
    rows = [
        {
            "exported ops": ", ".join(r["aot_ops"]),
            "runtime ops": ", ".join(r["runtime_ops"]),
            f"gap ({distance})": float(r["gap"][0]) if len(r["gap"]) else None,
        }
        for _, r in frame.iterrows()
    ]
    return {"rows": rows}


@demo("BundledProgram: tests that travel with the model")
def bundled_program(tamper: bool = False) -> dict[str, Any]:
    """Pack inputs and expected outputs into the program and let the runtime check them."""
    model, x = _example()
    manager = _build(False, x, model)
    cases = []
    for scale in (1.0, 2.0, -1.0):
        inputs = [x * scale]
        with torch.no_grad():
            expected = model(*inputs)
        if tamper and scale == 2.0:
            # A wrong expectation, to see what a failing check looks like.
            expected = expected + 0.1
        cases.append(bundled_config.MethodTestCase(inputs=inputs, expected_outputs=[expected]))
    suite = bundled_config.MethodTestSuite(method_name="forward", test_cases=cases)
    bundle = devtools.BundledProgram(manager, [suite])
    data = bundled_serialize.serialize_from_bundled_program_to_flatbuffer(bundle)
    # The runtime side, as in the bundled I/O docs: load the bundle and verify
    # each test case. These are the pybindings' own (underscore) entry points.
    loaded = portable_lib._load_bundled_program_from_buffer(data)
    results = {}
    for index in range(len(cases)):
        try:
            outputs = loaded.verify_result_with_bundled_expected_output("forward", index)
            results[f"case {index}"] = f"passed, output {tuple(outputs[0].shape)}"
        except RuntimeError as err:
            results[f"case {index}"] = f"failed: {str(err).splitlines()[0][:150]}"
    return {
        "facts": {
            "plain .pte bytes": len(manager.buffer),
            "bundled program bytes": len(data),
            "test cases": len(cases),
        },
        "verification": results,
    }
