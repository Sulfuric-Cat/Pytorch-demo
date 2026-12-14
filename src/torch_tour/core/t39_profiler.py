"""core/39 · Profiler.

Guessing where a model spends its time is wrong more often than right. The
profiler records every operator with its duration, memory and call stack, so an
optimization starts from a measurement. The same tool counts FLOPs, the
hardware-independent cost of a model.

Docs: https://docs.pytorch.org/docs/2.15/profiler.html
      https://docs.pytorch.org/docs/2.15/utils.html
"""

from __future__ import annotations

import json
import tempfile
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.profiler import ProfilerAction, ProfilerActivity, itt, profile, record_function
from torch.utils.flop_counter import FlopCounterMode, flop_registry, register_flop_formula

from torch_tour import data
from torch_tour.env import Unavailable, pick_device
from torch_tour.registry import Api, Topic, demo
from torch_tour.training import fit, full_batch

TOPIC = Topic(
    id="core/39",
    title="Profiler",
    summary=(
        "Measure where time and memory go: per-operator tables, a timeline of nested "
        "events, Chrome traces, scheduled profiling of a training loop, and FLOP counts."
    ),
    apis=(
        Api("torch.profiler.profile"),
        Api("torch.profiler.profile.key_averages"),
        Api("torch.profiler.profile.events"),
        Api("torch.profiler.profile.step"),
        Api("torch.profiler.profile.export_chrome_trace"),
        Api("torch.profiler.profile.export_stacks"),
        Api("torch.profiler.profile.add_metadata"),
        Api("torch.profiler.profile.add_metadata_json"),
        Api("torch.profiler.profile.get_trace_id"),
        Api("torch.profiler.profile.toggle_collection_dynamic"),
        Api("torch.profiler.record_function"),
        Api("torch.profiler.supported_activities"),
        Api("torch.profiler.kineto_available"),
        Api("torch.profiler.ProfilerActivity"),
        Api("torch.profiler.ProfilerAction"),
        Api("torch.profiler.schedule"),
        Api("torch.profiler.tensorboard_trace_handler"),
        Api("torch.profiler.ExecutionTraceObserver"),
        Api("torch.profiler.ProfilerActivityConfig"),
        Api("torch.profiler.PerformanceMetricsConfig"),
        Api("torch.profiler.CuspyConfig"),
        Api("torch.profiler.itt.is_available"),
        Api("torch.profiler.itt.mark"),
        Api("torch.profiler.itt.range"),
        Api("torch.profiler.itt.range_push"),
        Api("torch.profiler.itt.range_pop"),
        Api("torch.utils.flop_counter.FlopCounterMode"),
        Api("torch.utils.flop_counter.register_flop_formula"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/profiler.html",
        "https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html",
        "https://ui.perfetto.dev",
    ),
)


def _cnn(width: int = 8) -> nn.Sequential:
    """A CNN small enough to profile in milliseconds, with one layer of each common kind."""
    return nn.Sequential(
        nn.Conv2d(3, width, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(width, 2 * width, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(2 * width, 10),
    )


def _activities() -> list[ProfilerActivity]:
    # Ask what this build can record instead of hardcoding CUDA: the set holds
    # CPU everywhere and adds CUDA or XPU only where that backend exists.
    return sorted(torch.profiler.supported_activities(), key=lambda a: a.value)


def _ms(microseconds: float) -> float:
    return round(microseconds / 1000, 4)


@demo("profile and record_function: a table of operators")
def profile_operators(
    batch: int = 8, size: int = 32, sort_by: str = "self_cpu_time_total", top: int = 10
) -> dict[str, Any]:
    """Profile one forward and backward pass and aggregate the events by operator name.

    "Self" time excludes the operators an operator calls, so it answers "where is
    the time really spent". "Total" time includes children and answers "what does
    this call cost me".
    """
    device = pick_device()
    model = _cnn().to(device)
    x = torch.randn(batch, 3, size, size, device=device)
    # Run once before profiling. The first call pays one-off costs (thread pool
    # start, lazy library initialization) that would otherwise top the table.
    model(x)

    with profile(activities=_activities()) as prof:
        # record_function adds a named range to the trace, so the table and the
        # timeline show your own phases next to the aten:: operators.
        with record_function("forward"):
            loss = model(x).sum()
        with record_function("backward"):
            loss.backward()

    averages = prof.key_averages()
    total = averages.self_cpu_time_total
    rows = [
        {
            "name": e.key,
            "calls": e.count,
            "self CPU ms": _ms(e.self_cpu_time_total),
            "total CPU ms": _ms(e.cpu_time_total),
            "self CPU %": round(100 * e.self_cpu_time_total / total, 1),
            # Accelerator time is recorded separately; it stays 0 on a CPU-only machine.
            "self device ms": _ms(e.self_device_time_total),
        }
        for e in sorted(averages, key=lambda e: -getattr(e, sort_by))[:top]
    ]
    return {
        "device": str(device),
        "activities": [a.name for a in _activities()],
        "kineto_available": torch.profiler.kineto_available(),
        "events recorded": len(prof.events()),
        "distinct operators": len(averages),
        "rows": rows,
        # The same data as the text table most tutorials print.
        "table": averages.table(sort_by=sort_by, row_limit=top, max_name_column_width=40),
    }


@demo("Timeline: nested events over time")
def profiler_timeline(
    batch: int = 8, size: int = 32, max_depth: int = 4, modules: bool = True
) -> dict[str, Any]:
    """Every recorded event with its start, duration and nesting depth.

    This is the data behind a trace viewer: each event is a bar, and the bars of
    the events it calls sit one row below it.
    """
    device = pick_device()
    model = _cnn().to(device)
    x = torch.randn(batch, 3, size, size, device=device)
    model(x)  # warm up, as above

    # with_stack=True also records Python calls, among them one event per
    # nn.Module call ("nn.Module: Conv2d_0"). That is what ties an aten::
    # operator back to the layer of the model that ran it.
    with profile(activities=_activities(), with_stack=modules) as prof:
        with record_function("forward"):
            loss = model(x).sum()
        with record_function("backward"):
            loss.backward()

    def shown(e: Any) -> bool:
        # Plain Python frames (module.py, container.py, ...) would bury the
        # picture in rows; only the nn.Module events among them are kept.
        return e.name != "[memory]" and (
            not e.is_python_function or e.name.startswith("nn.Module: ")
        )

    events = []
    kept = [e for e in prof.events() if shown(e)]
    origin = min(e.time_range.start for e in kept)
    for e in kept:
        # The profiler links each event to the event that was running when it
        # started; counting the kept ancestors gives the row to draw it in.
        depth, parent = 0, e.cpu_parent
        while parent is not None:
            depth, parent = depth + shown(parent), parent.cpu_parent
        if depth > max_depth:
            continue
        if e.is_user_annotation:
            kind = "label"
        elif e.name.startswith("nn.Module: "):
            kind = "module"
        elif e.name.startswith("aten::"):
            kind = "operator"
        else:
            kind = "autograd"  # backward nodes such as AddmmBackward0
        name = e.name.removeprefix("nn.Module: ")
        events.append(
            {
                "name": name.replace("autograd::engine::evaluate_function: ", "eval "),
                "start ms": _ms(e.time_range.start - origin),
                "duration ms": _ms(e.time_range.end - e.time_range.start),
                "depth": depth,
                "kind": kind,
                "thread": e.thread,
            }
        )
    return {
        "events": events,
        "events recorded": len(prof.events()),
        "events shown": len(events),
        "threads": sorted({e["thread"] for e in events}),
    }


@demo("Memory profiling: which operators allocate")
def memory_profile(
    batch: int = 8, size: int = 32, no_grad: bool = False, top: int = 8
) -> dict[str, Any]:
    """profile_memory=True attributes every allocation and release to an event.

    The curve built from those events shows something a table cannot: while
    gradients are enabled, the autograd graph keeps the activations that the
    backward pass needs until the output is dropped. Under no_grad each one is
    released as soon as the next layer has consumed it, so the peak is lower.
    """
    model = _cnn()
    x = torch.randn(batch, 3, size, size)
    model(x)

    # CPU activity only: the numbers below are the CPU allocator's. On an
    # accelerator the same fields exist as *_device_memory_usage.
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        with torch.set_grad_enabled(not no_grad):
            out = model(x)
        # Dropping the last reference releases the output and, with it, the
        # graph and everything the graph saved for the backward pass.
        del out

    averages = prof.key_averages()
    ranked = sorted(averages, key=lambda e: -abs(e.self_cpu_memory_usage))
    rows = [
        {
            "name": e.key,
            "calls": e.count,
            # Self: bytes allocated minus bytes released by this operator itself.
            # Releases that happen between operators are listed as "[memory]".
            "self CPU bytes": e.self_cpu_memory_usage,
            # Total: including the operators it called.
            "total CPU bytes": e.cpu_memory_usage,
        }
        for e in ranked[:top]
        if e.self_cpu_memory_usage != 0
    ]
    # A running sum over the events in time order gives the memory the profiled
    # region holds at each moment, and its peak.
    timeline, live = [], 0
    changes = [e for e in prof.events() if e.self_cpu_memory_usage != 0]
    origin = min(e.time_range.start for e in prof.events())
    for e in sorted(changes, key=lambda e: e.time_range.start):
        live += e.self_cpu_memory_usage
        timeline.append(
            {
                "ms": _ms(e.time_range.start - origin),
                "event": e.name,
                "change bytes": e.self_cpu_memory_usage,
                "live bytes": live,
            }
        )
    return {
        "rows": rows,
        "timeline": timeline,
        "peak live bytes": max((p["live bytes"] for p in timeline), default=0),
        "live bytes at the end": live,
    }


@demo("Shapes, stacks, modules and FLOPs per operator")
def shapes_stacks_flops(batch: int = 8, size: int = 32) -> dict[str, Any]:
    """The optional recorders: input shapes, Python call stacks and FLOP estimates.

    Each one adds overhead, so they are off by default; switch them on when the
    plain table does not tell you which call site or which shape is the slow one.
    """
    model = _cnn()
    x = torch.randn(batch, 3, size, size)
    model(x)

    with profile(
        activities=[ProfilerActivity.CPU], record_shapes=True, with_stack=True, with_flops=True
    ) as prof:
        model(x)

    # The same operator can be fast for one shape and slow for another; grouping
    # by input shape keeps those cases apart instead of averaging them.
    by_shape = [
        {"name": e.key, "input shapes": str(e.input_shapes), "calls": e.count}
        for e in prof.key_averages(group_by_input_shape=True)
        if e.key == "aten::conv2d"
    ]
    # with_stack records the Python calls as events of their own, so the call
    # stack of an operator is the chain of its parents.
    stack, parent = [], next(e for e in prof.events() if e.name == "aten::conv2d").cpu_parent
    while parent is not None:
        stack.append(parent.name)
        parent = parent.cpu_parent
    # Among those Python events is one per nn.Module call: time per layer, which
    # the operator table cannot give because both convolutions share one name.
    per_module = [
        {"module": e.name.removeprefix("nn.Module: "), "total CPU ms": _ms(e.cpu_time_total)}
        for e in prof.events()
        if e.name.startswith("nn.Module: ")
    ]

    # with_modules is deprecated: it only ever recorded TorchScript modules. The
    # replacement is with_stack=True, as used above.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with profile(activities=[ProfilerActivity.CPU], with_modules=True):
            pass
    return {
        "conv2d grouped by input shape": by_shape,
        "python stack of the first conv2d (innermost first)": stack,
        "time per module": per_module,
        # The profiler only knows formulas for matrix multiplication and 2-D
        # convolution; every other operator reports no FLOPs here.
        "flops by operator (with_flops)": {e.key: e.flops for e in prof.key_averages() if e.flops},
        "with_modules=True warns": (
            f"{caught[0].category.__name__}: {str(caught[0].message)[:60]}"
            if caught
            else "no warning"
        ),
    }


@demo("Exporting a trace: Chrome JSON, stacks, metadata")
def export_traces(batch: int = 8, size: int = 32) -> dict[str, Any]:
    """Write the trace to files that other tools read, and report what is in them."""
    model = _cnn()
    x = torch.randn(batch, 3, size, size)
    model(x)

    # Stack export only produces output when Kineto runs in verbose mode. The
    # switch lives in the experimental config, which has no stability guarantee.
    verbose = torch._C._profiler._ExperimentalConfig(verbose=True)
    with profile(
        activities=[ProfilerActivity.CPU], with_stack=True, experimental_config=verbose
    ) as prof:
        # Metadata ends up as top-level keys of the JSON file: a place for the
        # git commit or the hyperparameters of the run that was profiled.
        prof.add_metadata("model", "small CNN")
        prof.add_metadata_json("config", json.dumps({"batch": batch, "size": size}))
        model(x).sum().backward()

    out: dict[str, Any] = {"trace id": prof.get_trace_id()}
    with tempfile.TemporaryDirectory() as folder:
        trace = Path(folder) / "trace.json"
        prof.export_chrome_trace(str(trace))
        content = json.loads(trace.read_text("utf-8"))
        out["chrome trace bytes"] = trace.stat().st_size
        out["trace events"] = len(content["traceEvents"])
        out["metadata: model"] = content["model"]
        out["metadata: config"] = content["config"]
        out["how to open"] = "drag the file into https://ui.perfetto.dev or chrome://tracing"
        # A profile hands its trace over once: a second export of the same
        # profile fails, so export to one file and copy it if you need two.
        try:
            prof.export_chrome_trace(str(Path(folder) / "again.json"))
            out["second export of the same profile"] = "worked"
        except RuntimeError as err:
            out["second export of the same profile"] = f"RuntimeError: {err}"

        # One line per distinct stack with its accumulated self time: the input
        # format of flame graph tools (flamegraph.pl, speedscope).
        stacks = Path(folder) / "stacks.txt"
        prof.export_stacks(str(stacks), metric="self_cpu_time_total")
        lines = stacks.read_text("utf-8").splitlines()
        out["export_stacks lines"] = len(lines)
        out["deepest stack line"] = max(lines, key=lambda s: s.count(";"), default="")[-160:]
    return out


@demo("schedule: profile some steps of a training loop", slow=True, fast={"steps": 8})
def scheduled_profiling(
    steps: int = 12,
    wait: int = 1,
    warmup: int = 1,
    active: int = 2,
    repeat: int = 2,
    skip_first: int = 1,
    writer: Any = None,
) -> Iterator[dict[str, Any]]:
    """Profile `active` steps out of every cycle of a real training loop.

    Profiling every step of a long run would produce gigabytes of trace and slow
    training down. A schedule records short windows instead; the handler passed
    as on_trace_ready is called at the end of each window.
    """
    x, y = data.blobs(n=120, classes=3)
    model = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 3))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    plan = torch.profiler.schedule(
        wait=wait, warmup=warmup, active=active, repeat=repeat, skip_first=skip_first
    )
    windows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as folder:
        # The handler writes one Chrome trace per window into the folder, named
        # <worker>.<timestamp>.pt.trace.json. Pass a distinct worker_name per
        # process in distributed runs so that the files do not overwrite each other.
        save = torch.profiler.tensorboard_trace_handler(folder, worker_name="tour")

        def on_trace_ready(prof: profile) -> None:
            top = max(prof.key_averages(), key=lambda e: e.self_cpu_time_total)
            windows.append({"ready at step": prof.step_num, "top operator": top.key})
            save(prof)

        with profile(
            activities=[ProfilerActivity.CPU], schedule=plan, on_trace_ready=on_trace_ready
        ) as prof:
            loop = fit(
                model,
                nn.functional.cross_entropy,
                optimizer,
                full_batch(x, y),
                steps=steps,
                writer=writer,
            )
            for record in loop:
                # The action the schedule chose for the step that just ran.
                action = plan(record.step - 1)
                # step() tells the profiler that one iteration ended. Without it
                # the schedule never advances and nothing is recorded.
                prof.step()
                files = sorted(p.name for p in Path(folder).iterdir())
                yield {
                    "step": record.step,
                    "loss": record.loss,
                    "action": action.name,
                    "recording": action in (ProfilerAction.RECORD, ProfilerAction.RECORD_AND_SAVE),
                    "windows": list(windows),
                    "trace files": len(files),
                    "last file": files[-1] if files else "",
                }


@demo("Profile only part of a region, and manual start and stop")
def toggle_collection(size: int = 64) -> dict[str, Any]:
    """Pause and resume collection inside one profile, or drive it without `with`."""
    a = torch.randn(size, size)
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        torch.mm(a, a)
        # Switch recording off around code you do not care about (data loading,
        # logging), so that it neither costs overhead nor clutters the table.
        prof.toggle_collection_dynamic(False, [ProfilerActivity.CPU])
        torch.linalg.svd(a)
        prof.toggle_collection_dynamic(True, [ProfilerActivity.CPU])
        torch.fft.fft(a)
    names = {e.key for e in prof.key_averages()}

    # start() and stop() do what the with-statement does, for code where the
    # region to profile does not fit into one block (callbacks, notebooks).
    manual = profile(activities=[ProfilerActivity.CPU])
    manual.start()
    torch.mm(a, a)
    manual.stop()
    return {
        "aten::mm recorded": "aten::mm" in names,
        "aten::linalg_svd recorded (collection was off)": "aten::linalg_svd" in names,
        "aten::fft_fft recorded": "aten::fft_fft" in names,
        "manual start/stop recorded": sorted(e.key for e in manual.key_averages())[:3],
    }


@demo("Execution trace: a replayable record of every operator call")
def execution_trace(batch: int = 4, size: int = 16) -> dict[str, Any]:
    """ExecutionTraceObserver stores each call with its argument shapes and types.

    A profile answers "how long did it take"; an execution trace answers "what
    exactly was called", in enough detail for benchmark tools to replay the
    workload without the model code.
    """
    model = _cnn()
    x = torch.randn(batch, 3, size, size)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "execution_trace.json"
        # Only one observer can exist per process, so it is always unregistered
        # again; that call also finishes the output file.
        observer = torch.profiler.ExecutionTraceObserver().register_callback(str(path))
        try:
            with profile(activities=[ProfilerActivity.CPU], execution_trace_observer=observer):
                model(x)
        finally:
            observer.unregister_callback()
        content = json.loads(path.read_text("utf-8"))
        conv = next(n for n in content["nodes"] if n["name"] == "aten::conv2d")
        return {
            "file bytes": path.stat().st_size,
            "top-level keys": sorted(content),
            "nodes": len(content["nodes"]),
            "conv2d input shapes": str(conv["inputs"]["shapes"][:3]),
            "conv2d input types": str(conv["inputs"]["types"][:3]),
        }


@demo("Profiling an accelerator", requires=("accelerator",))
def accelerator_profile(batch: int = 32, size: int = 64, top: int = 8) -> list[dict[str, Any]]:
    """Record device kernels next to the CPU operators that launched them.

    Accelerator work is asynchronous: the CPU-side operator returns as soon as the
    kernel is queued. Only the device activity shows how long the kernel ran,
    which is why sorting by CPU time misleads on a GPU.
    """
    device = pick_device()
    model = _cnn(32).to(device)
    x = torch.randn(batch, 3, size, size, device=device)
    model(x)  # the first call compiles or selects kernels; keep that out of the trace
    with profile(activities=_activities()) as prof:
        model(x).sum().backward()
        # Wait for queued kernels, or the profile ends before they have run.
        torch.accelerator.synchronize()
    ranked = sorted(prof.key_averages(), key=lambda e: -e.self_device_time_total)
    return [
        {
            "name": e.key,
            "calls": e.count,
            "self CPU ms": _ms(e.self_cpu_time_total),
            "self device ms": _ms(e.self_device_time_total),
        }
        for e in ranked[:top]
    ]


@demo("Activity configuration objects (hardware counters, Cuspy)")
def activity_configs() -> dict[str, str]:
    """The objects that select fine-grained activity types and GPU hardware counters.

    They only take effect with a CUDA or XPU build, so here they are constructed
    and shown, not passed to a profile.
    """
    # Hardware counters are sampled by the GPU driver; the metric names are
    # backend-specific strings, this one is an NVIDIA CUPTI metric.
    counters = torch.profiler.PerformanceMetricsConfig(
        metric_names=["sm__throughput.avg.pct_of_peak_sustained_elapsed"], sampling_interval_ms=1.0
    )
    # Cuspy is the newer CUDA collector; it can also record CUDA-graph dependencies.
    cuspy = torch.profiler.CuspyConfig(enable_graph_dependencies=True)
    config = torch.profiler.ProfilerActivityConfig(profiler_configs=[counters])
    return {
        "PerformanceMetricsConfig": repr(counters),
        "CuspyConfig": repr(cuspy),
        "ProfilerActivityConfig": repr(config),
        "how it is passed": "profile(activities=[CPU, {ProfilerActivity.CUDA: config}])",
        "ProfilerActivity members": ", ".join(ProfilerActivity.__members__),
        # DEVICE_STOPPED is set by the profiler itself; a schedule must not return it.
        "ProfilerAction members": ", ".join(a.name for a in ProfilerAction),
    }


@demo("FlopCounterMode: the cost of a model in FLOPs")
def flop_counts(batch: int = 1, size: int = 32, width: int = 8, depth: int = 2) -> dict[str, Any]:
    """Count floating point operations per module, without timing anything.

    FLOPs do not depend on the machine or on its load, so they compare model
    designs fairly. They are not a speed measurement: memory traffic and
    operators without a formula (activations, pooling) are not counted. The
    built-in formulas count one multiply-add as two operations.
    """
    model = _cnn(width)
    x = torch.randn(batch, 3, size, size)
    # display=False keeps the mode from printing its table when the block ends.
    with FlopCounterMode(display=False, depth=depth) as counter:
        model(x)
    per_module = {
        name: sum(ops.values())
        for name, ops in counter.get_flop_counts().items()
        # "Global" repeats the total; the root module already shows it.
        if name != "Global"
    }
    return {
        "total flops": counter.get_total_flops(),
        "per module": per_module,
        "table": counter.get_table(depth),
    }


def _custom_ops() -> tuple[Any, Any]:
    """Two identical custom operators, defined once per process: one will get a
    FLOP formula, the other never does."""
    try:
        return torch.ops.tour39.scores, torch.ops.tour39.scores_no_formula
    except AttributeError:
        pass

    def scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return q @ k.transpose(-1, -2)

    for name in ("scores", "scores_no_formula"):
        op = torch.library.custom_op(f"tour39::{name}", scores, mutates_args=())
        # The fake implementation tells shape-only tracing what comes out.
        op.register_fake(lambda q, k: q.new_empty(*q.shape[:-1], k.shape[-2]))
    return torch.ops.tour39.scores, torch.ops.tour39.scores_no_formula


def _scores_flop(q_shape, k_shape, *args, out_shape=None, **kwargs) -> int:
    """FLOPs of q @ k.T from the shapes alone, in the convention of the built-in
    formulas: every multiply-add counts as two operations."""
    return q_shape[-2] * k_shape[-2] * 2 * q_shape[-1]


@demo("register_flop_formula: teach the counter a custom operator")
def custom_flop_formula(rows: int = 16, cols: int = 24, dim: int = 8) -> dict[str, Any]:
    """Give a custom operator a FLOP formula so that it shows up in the count.

    An operator without a formula still runs and silently counts as 0 FLOPs, so
    a model built on custom operators looks cheaper than it is.
    """
    op, plain = _custom_ops()
    q, k = torch.randn(rows, dim), torch.randn(cols, dim)

    with FlopCounterMode(display=False) as silent:
        plain(q, k)

    # custom_mapping gives one counter its own formulas. Nothing global changes,
    # which makes it the right tool for a one-off measurement.
    with FlopCounterMode(display=False, custom_mapping={plain: _scores_flop}) as mapped:
        plain(q, k)

    # register_flop_formula adds the formula for every counter in the process.
    # The registry rejects a second registration of the same operator, so code
    # that may run twice has to check first.
    if op not in flop_registry:
        register_flop_formula(op)(_scores_flop)
    with FlopCounterMode(display=False) as registered:
        op(q, k)
    return {
        "flops without a formula": silent.get_total_flops(),
        "flops with custom_mapping": mapped.get_total_flops(),
        "flops after register_flop_formula": registered.get_total_flops(),
        "expected rows * cols * 2 * dim": rows * cols * 2 * dim,
    }


@demo("ITT: annotations for Intel VTune")
def itt_annotations() -> dict[str, Any]:
    """Mark ranges that Intel VTune shows on its timeline.

    The calls are cheap no-ops unless the process runs under VTune, so they can
    stay in production code. Nothing can be read back from Python.
    """
    if not itt.is_available():
        raise Unavailable(
            "This build of torch has no ITT support.",
            "ITT is compiled into the x86 Linux and Windows builds.",
        )
    # range_push and range_pop must be balanced; the context manager form cannot
    # get that wrong, even when the body raises.
    depth_pushed = itt.range_push("data loading")
    depth_popped = itt.range_pop()
    with itt.range("training step {}", 1):
        itt.mark("checkpoint saved")
    return {
        "itt.is_available()": True,
        "range_push returned": str(depth_pushed),
        "range_pop returned": str(depth_popped),
        "where the output goes": "to Intel VTune, when the process runs under it",
    }
