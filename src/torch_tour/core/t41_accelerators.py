"""core/41 · Accelerators and device memory.

Code that names "cuda" runs on one kind of machine. `torch.accelerator` asks for
whatever this machine has (CUDA, MPS, XPU, MTIA) through one API, and the
per-backend modules add the details: device properties, the caching allocator's
statistics, streams, events and graphs. Knowing how device memory is reserved,
cached and released is what turns an out-of-memory error into a fixable bug.

Docs: https://docs.pytorch.org/docs/2.15/accelerator.html
      https://docs.pytorch.org/docs/2.15/cpu.html
      https://docs.pytorch.org/docs/2.15/cuda.html
      https://docs.pytorch.org/docs/2.15/torch_cuda_memory.html
      https://docs.pytorch.org/docs/2.15/mps.html
      https://docs.pytorch.org/docs/2.15/xpu.html
"""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import torch
from torch import nn

from torch_tour import data
from torch_tour.env import Unavailable, pick_device
from torch_tour.registry import Api, Topic, demo
from torch_tour.training import accuracy, fit, full_batch

TOPIC = Topic(
    id="core/41",
    title="Accelerators and device memory",
    summary=(
        "The device-agnostic torch.accelerator API, what torch.cpu offers for portable "
        "code, device memory statistics, streams, events and graphs, and the CUDA, MPS "
        "and XPU modules behind them. Queries run anywhere; the rest needs the hardware."
    ),
    apis=(
        Api("torch.accelerator.is_available"),
        Api("torch.accelerator.current_accelerator"),
        Api("torch.accelerator.device_count"),
        Api("torch.accelerator.current_device_index"),
        Api("torch.accelerator.set_device_index"),
        Api("torch.accelerator.device_index"),
        Api("torch.accelerator.synchronize"),
        Api("torch.accelerator.current_stream"),
        Api("torch.accelerator.set_stream"),
        Api("torch.accelerator.get_device_capability"),
        Api("torch.accelerator.memory_allocated"),
        Api("torch.accelerator.max_memory_allocated"),
        Api("torch.accelerator.memory_reserved"),
        Api("torch.accelerator.max_memory_reserved"),
        Api("torch.accelerator.memory_stats"),
        Api("torch.accelerator.reset_peak_memory_stats"),
        Api("torch.accelerator.reset_accumulated_memory_stats"),
        Api("torch.accelerator.empty_cache"),
        Api("torch.accelerator.empty_host_cache"),
        Api("torch.accelerator.get_memory_info"),
        Api("torch.accelerator.Graph"),
        Api("torch.Stream"),
        Api("torch.Event"),
        Api("torch.get_device_module"),
        Api("torch.cpu.is_available"),
        Api("torch.cpu.device_count"),
        Api("torch.cpu.current_device"),
        Api("torch.cpu.set_device"),
        Api("torch.cpu.is_initialized"),
        Api("torch.cpu.synchronize"),
        Api("torch.cpu.current_stream"),
        Api("torch.cpu.stream"),
        Api("torch.cpu.Stream"),
        Api("torch.cpu.Event"),
        Api("torch.cpu.StreamContext"),
        Api("torch.cpu.get_capabilities"),
        Api("torch.Tensor.pin_memory"),
        Api("torch.Tensor.is_pinned"),
        Api("torch.cuda.is_available"),
        Api("torch.cuda.device_count"),
        Api("torch.cuda.is_initialized"),
        Api("torch.cuda.current_device"),
        Api("torch.cuda.device"),
        Api("torch.cuda.get_device_name"),
        Api("torch.cuda.get_device_properties"),
        Api("torch.cuda.get_device_capability"),
        Api("torch.cuda.get_arch_list"),
        Api("torch.cuda.is_bf16_supported"),
        Api("torch.cuda.is_tf32_supported"),
        Api("torch.cuda.mem_get_info"),
        Api("torch.cuda.memory_allocated"),
        Api("torch.cuda.memory_reserved"),
        Api("torch.cuda.max_memory_allocated"),
        Api("torch.cuda.reset_peak_memory_stats"),
        Api("torch.cuda.memory_stats"),
        Api("torch.cuda.memory_summary"),
        Api("torch.cuda.memory_snapshot"),
        Api("torch.cuda.empty_cache"),
        Api("torch.cuda.OutOfMemoryError"),
        Api("torch.cuda.synchronize"),
        Api("torch.cuda.Stream"),
        Api("torch.cuda.Event"),
        Api("torch.cuda.stream"),
        Api("torch.cuda.current_stream"),
        Api("torch.cuda.default_stream"),
        Api("torch.cuda.manual_seed_all"),
        Api("torch.cuda.CUDAGraph", stability="beta"),
        Api("torch.cuda.graph", stability="beta"),
        Api("torch.cuda.make_graphed_callables", stability="beta"),
        Api("torch.cuda.nvtx.mark"),
        Api("torch.cuda.nvtx.range"),
        Api("torch.cuda.nvtx.range_push"),
        Api("torch.cuda.nvtx.range_pop"),
        Api("torch.cuda.jiterator._create_jit_fn", stability="beta"),
        Api("torch.cuda.tunable.is_enabled"),
        Api("torch.cuda.tunable.tuning_is_enabled"),
        Api("torch.cuda.tunable.get_filename"),
        Api("torch.cuda.memory._record_memory_history"),
        Api("torch.cuda.memory._snapshot"),
        Api("torch.cuda.memory._dump_snapshot"),
        Api("torch.mps.is_available"),
        Api("torch.mps.device_count"),
        Api("torch.mps.current_allocated_memory"),
        Api("torch.mps.driver_allocated_memory"),
        Api("torch.mps.recommended_max_memory"),
        Api("torch.mps.empty_cache"),
        Api("torch.mps.synchronize"),
        Api("torch.mps.manual_seed"),
        Api("torch.mps.compile_shader"),
        Api("torch.mps.profiler.profile"),
        Api("torch.xpu.is_available"),
        Api("torch.xpu.device_count"),
        Api("torch.xpu.current_device"),
        Api("torch.xpu.get_device_name"),
        Api("torch.xpu.get_device_properties"),
        Api("torch.xpu.mem_get_info"),
        Api("torch.xpu.memory_allocated"),
        Api("torch.xpu.memory_reserved"),
        Api("torch.xpu.synchronize"),
        Api("torch.xpu.empty_cache"),
        Api("torch.backends.cudnn.flags"),
        Api("torch.backends.cuda.flash_sdp_enabled", stability="beta"),
        Api("torch.backends.cuda.enable_flash_sdp", stability="beta"),
        Api("torch.backends.cuda.mem_efficient_sdp_enabled", stability="beta"),
        Api("torch.backends.cuda.enable_mem_efficient_sdp", stability="beta"),
        Api("torch.backends.cuda.math_sdp_enabled", stability="beta"),
        Api("torch.backends.cuda.enable_math_sdp", stability="beta"),
        Api("torch.backends.cuda.cudnn_sdp_enabled", stability="beta"),
        Api("torch.backends.cuda.enable_cudnn_sdp", stability="beta"),
        Api("torch.backends.cuda.is_flash_attention_available"),
        Api("torch.backends.cuda.SDPAParams"),
        Api("torch.backends.cuda.can_use_flash_attention"),
        Api("torch.backends.cuda.can_use_efficient_attention"),
        Api("torch.backends.cuda.can_use_cudnn_attention"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/accelerator.html",
        "https://docs.pytorch.org/docs/2.15/notes/cuda.html",
        "https://docs.pytorch.org/docs/2.15/torch_cuda_memory.html",
        "https://docs.pytorch.org/docs/2.15/notes/mps.html",
        "https://docs.pytorch.org/docs/2.15/backends.html",
    ),
)


def _ask(call: Callable[[], Any]) -> str:
    """The result of a query, or the error it raises, as text. Lets one table show
    both what an accelerator machine reports and how a CPU machine refuses."""
    try:
        return str(call())
    except Exception as err:
        first = str(err).strip().splitlines()[0] if str(err).strip() else ""
        return f"{type(err).__name__}: {first[:90]}"


def _mb(n_bytes: int) -> float:
    return round(n_bytes / 2**20, 3)


@demo("torch.accelerator: one API for every device type")
def accelerator_queries() -> list[dict[str, Any]]:
    """Every torch.accelerator query, with what it answers on this machine.

    Three of them are safe everywhere and are what portable code branches on. The
    rest address a device, so they raise a RuntimeError when there is none: guard
    them with is_available() instead of catching the error.
    """
    acc = torch.accelerator
    # (call as you would write it, function, what it tells you on an accelerator)
    queries: list[tuple[str, Callable[[], Any], str]] = [
        ("is_available()", acc.is_available, "built in, driver present, a device visible"),
        (
            "current_accelerator()",
            acc.current_accelerator,
            "device type this build was compiled for (cuda, mps, xpu, mtia) or None",
        ),
        (
            "current_accelerator(check_available=True)",
            # The plain call only knows the build; this one also checks the machine.
            lambda: acc.current_accelerator(check_available=True),
            "the same, but None when no such device is usable right now",
        ),
        ("device_count()", acc.device_count, "number of devices of that type"),
        ("current_device_index()", acc.current_device_index, "index new tensors go to"),
        (
            "get_device_capability()",
            lambda: sorted(str(d) for d in acc.get_device_capability()["supported_dtypes"]),
            "dtypes the device can allocate (MPS has no float64, for example)",
        ),
        (
            "get_memory_info()",
            acc.get_memory_info,
            "(free, total) bytes of the device, across all processes",
        ),
        ("memory_allocated()", acc.memory_allocated, "bytes held by live tensors"),
        ("memory_reserved()", acc.memory_reserved, "bytes the caching allocator holds"),
        ("max_memory_allocated()", acc.max_memory_allocated, "peak of memory_allocated"),
        ("max_memory_reserved()", acc.max_memory_reserved, "peak of memory_reserved"),
        ("len(memory_stats())", lambda: len(acc.memory_stats()), "allocator counters"),
        ("current_stream()", acc.current_stream, "the queue operations are submitted to"),
        ("synchronize()", acc.synchronize, "wait until the device has finished its queue"),
    ]
    return [
        {"torch.accelerator.": name, "here": _ask(call), "what it reports": meaning}
        for name, call, meaning in queries
    ]


@demo("torch.cpu: the same interface for the CPU")
def cpu_module() -> dict[str, Any]:
    """torch.cpu mirrors the device modules so that generic code needs no special case.

    Its streams and events do nothing, because CPU operators are synchronous. They
    exist so that `torch.get_device_module(device).synchronize()` works for any
    device, including "cpu".
    """
    cpu = torch.cpu
    stream, event = cpu.Stream(), cpu.Event()
    # On the CPU "selecting a stream" changes nothing; the context manager is a
    # StreamContext, exactly like the one torch.cuda.stream returns.
    with cpu.stream(stream) as selected:
        inside = type(cpu.current_stream()).__name__
    event.record(stream)
    stream.wait_event(event)
    return {
        "torch.cpu.is_available()": cpu.is_available(),
        # One CPU device, however many cores it has.
        "torch.cpu.device_count()": cpu.device_count(),
        "torch.cpu.current_device()": cpu.current_device(),
        "torch.cpu.is_initialized()": cpu.is_initialized(),
        "torch.cpu.set_device('cpu')": str(cpu.set_device("cpu")),
        "torch.cpu.synchronize()": str(cpu.synchronize()),
        "with torch.cpu.stream(s): current_stream()": inside,
        "the with-block yields": str(selected),
        "type(torch.cpu.StreamContext(s))": type(cpu.StreamContext(stream)).__name__,
        "event.query() (always done)": event.query(),
        "torch.get_device_module('cpu')": torch.get_device_module("cpu").__name__,
        "torch.get_device_module(pick_device())": torch.get_device_module(pick_device()).__name__,
    }


_CPU_FAMILIES = {
    "SSE": ("sse", "sse2", "sse3", "ssse3", "sse4_1", "sse4_2", "sse4a"),
    "AVX": ("avx", "avx2", "avx_vnni", "f16c", "fma3", "fma4"),
    "AVX-512": (
        "avx512_f",
        "avx512_cd",
        "avx512_dq",
        "avx512_bw",
        "avx512_vl",
        "avx512_vnni",
        "avx512_bf16",
        "avx512_fp16",
    ),
    "AVX10 / AMX": ("avx10_1", "avx10_2", "amx_tile", "amx_int8", "amx_bf16", "amx_fp16"),
    "Arm": ("neon", "fp16_arith", "bf16", "i8mm", "dot", "sve", "sve2", "sme", "sme2"),
}


@demo("torch.cpu.get_capabilities: the instruction sets of this CPU")
def cpu_capabilities() -> dict[str, Any]:
    """What the CPU supports, detected at runtime.

    torch picks vectorized kernels by these flags. They explain why the same
    wheel is faster on one machine than another, and whether bfloat16 or float16
    autocast on CPU has hardware support (avx512_bf16, amx_bf16, avx512_fp16).
    """
    caps = torch.cpu.get_capabilities()
    families = {}
    for family, names in _CPU_FAMILIES.items():
        # A key that is absent is a feature of the other architecture.
        present = {name: bool(caps[name]) for name in names if name in caps}
        if present:
            families[family] = present
    return {
        "architecture": caps["architecture"],
        "capabilities reported": len(caps),
        "supported": sum(1 for v in caps.values() if v is True),
        "families": families,
        # The mapping is read-only: capabilities describe hardware, they cannot be set.
        "type": type(caps).__name__,
        "kernels dispatched for": torch.backends.cpu.get_cpu_capability(),
    }


@demo("torch.Stream and torch.Event")
def streams_and_events(size: int = 256) -> dict[str, Any]:
    """Device-agnostic streams and events, on whatever device this machine has.

    A stream is an ordered queue of device work; an event is a marker in a queue.
    Together they let you wait for exactly the work you care about and time it
    on the device's clock. On the CPU there is nothing to queue, so the stream
    is always idle and recording an event is refused.
    """
    device = pick_device()
    x = torch.randn(size, size, device=device)
    stream = torch.Stream(device)
    out: dict[str, Any] = {"device": str(device), "stream": repr(stream)}

    if device.type == "cpu":
        with stream:
            x @ x
        out["stream.query() (all work done)"] = stream.query()
        out["stream.synchronize()"] = str(stream.synchronize())
        out["stream.record_event()"] = _ask(stream.record_event)
        out["torch.Event()"] = repr(torch.Event(device))
        return out

    # enable_timing makes the event keep a device timestamp. The two events
    # bracket the matmul in the stream's own order, so the difference is the
    # time the device spent, without waiting on the host in between.
    start = torch.Event(device, enable_timing=True)
    end = torch.Event(device, enable_timing=True)
    with stream:
        # Inside the block, operations are queued on this stream.
        stream.record_event(start)
        y = x @ x
        stream.record_event(end)
    out["stream.query() right after queuing"] = stream.query()
    # Block the host until the event has been reached on the device.
    end.synchronize()
    out["end.query() after end.synchronize()"] = end.query()
    out["device milliseconds between the events"] = round(start.elapsed_time(end), 4)
    # Make later work on the default stream wait for this stream's results.
    torch.accelerator.current_stream().wait_stream(stream)
    out["result is finite"] = bool(torch.isfinite(y).all())
    return out


@demo("Selecting a device and a stream", requires=("accelerator",))
def device_index_and_stream() -> dict[str, Any]:
    """The current device index and current stream are per-thread settings."""
    acc = torch.accelerator
    before = acc.current_device_index()
    last = acc.device_count() - 1
    out: dict[str, Any] = {"device_count()": acc.device_count(), "current index": before}
    # The context manager switches for a block and switches back, which keeps a
    # helper function from changing the device of its caller.
    with acc.device_index(last):
        out[f"inside device_index({last})"] = acc.current_device_index()
        out["a tensor created with device=<type> lands on"] = str(
            torch.zeros(1, device=acc.current_accelerator()).device
        )
    try:
        # set_device_index is the permanent form. Prefer passing device= to
        # each call; a global current device is easy to lose track of.
        acc.set_device_index(last)
        out[f"after set_device_index({last})"] = acc.current_device_index()
    finally:
        acc.set_device_index(before)

    default = acc.current_stream()
    side = torch.Stream(acc.current_accelerator())
    try:
        acc.set_stream(side)
        out["stream after set_stream(new)"] = repr(acc.current_stream())
    finally:
        acc.set_stream(default)
    out["restored index"] = acc.current_device_index()
    return out


@demo("Allocated, reserved, cached: the memory statistics", requires=("accelerator",))
def memory_statistics(megabytes: int = 64) -> list[dict[str, Any]]:
    """Allocate and free a tensor and read the allocator's counters after each step.

    The caching allocator keeps freed blocks instead of returning them to the
    driver, because asking the driver is slow. That is why other tools (and
    get_memory_info) still show the memory as used after `del`: it is reserved,
    not allocated.
    """
    acc = torch.accelerator
    device = acc.current_accelerator()
    rows = []

    def snapshot(step: str) -> None:
        free, total = acc.get_memory_info()
        rows.append(
            {
                "step": step,
                "allocated MiB": _mb(acc.memory_allocated()),
                "reserved MiB": _mb(acc.memory_reserved()),
                "peak allocated MiB": _mb(acc.max_memory_allocated()),
                "device free MiB": _mb(free),
                "device total MiB": _mb(total),
            }
        )

    acc.empty_cache()
    # Peaks are "since the last reset": reset before the region you measure.
    acc.reset_peak_memory_stats()
    snapshot("start")
    x = torch.empty(megabytes * 2**20, dtype=torch.uint8, device=device)
    snapshot(f"after allocating {megabytes} MiB")
    del x
    snapshot("after del (cached, not returned)")
    # Hands unused cached blocks back to the driver. It does not free live
    # tensors and does not make your own process able to allocate more.
    acc.empty_cache()
    snapshot("after empty_cache()")
    # Pinned host memory has a cache of its own.
    acc.empty_host_cache()
    acc.reset_peak_memory_stats()
    snapshot("after reset_peak_memory_stats()")

    stats = acc.memory_stats()
    # The "accumulated" counters (total bytes ever allocated and freed) have
    # their own reset.
    acc.reset_accumulated_memory_stats()
    rows.append(
        {
            "step": f"memory_stats(): {len(stats)} counters",
            "allocated MiB": _mb(stats.get("allocated_bytes.all.current", 0)),
            "reserved MiB": _mb(stats.get("reserved_bytes.all.current", 0)),
            "peak allocated MiB": _mb(stats.get("allocated_bytes.all.peak", 0)),
            "device free MiB": None,
            "device total MiB": None,
        }
    )
    return rows


@demo("Memory over one training step", requires=("accelerator",))
def training_step_memory(batch: int = 256, width: int = 1024) -> list[dict[str, Any]]:
    """Device memory after each phase of a training step.

    The forward pass grows memory (activations are kept for backward), backward
    adds the gradients and then frees the graph, and the peak is what decides
    whether a batch size fits.
    """
    acc = torch.accelerator
    device = acc.current_accelerator()
    acc.empty_cache()
    acc.reset_peak_memory_stats()
    base = acc.memory_allocated()
    rows = []

    def mark(phase: str) -> None:
        # Wait for the device first: memory of queued work is not booked yet.
        acc.synchronize()
        rows.append(
            {
                "phase": phase,
                "allocated MiB": _mb(acc.memory_allocated() - base),
                "peak MiB": _mb(acc.max_memory_allocated() - base),
                "reserved MiB": _mb(acc.memory_reserved()),
            }
        )

    model = nn.Sequential(
        nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 10)
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters())
    mark("model on device")
    x = torch.randn(batch, width, device=device)
    y = torch.randint(0, 10, (batch,), device=device)
    mark("batch on device")
    loss = nn.functional.cross_entropy(model(x), y)
    mark("after forward")
    loss.backward()
    mark("after backward")
    optimizer.step()
    mark("after optimizer.step")
    # set_to_none=True (the default) releases the gradient tensors.
    optimizer.zero_grad(set_to_none=True)
    del loss
    mark("after zero_grad")
    return rows


@demo("torch.accelerator.Graph: capture once, replay many times", requires=("accelerator",))
def accelerator_graph(size: int = 2000, replays: int = 3) -> dict[str, Any]:
    """Record a sequence of device operations and replay it without Python overhead.

    Replaying skips the per-operator launch cost, which dominates small, fast
    operators. The graph is static: same shapes, same memory addresses, no
    data-dependent control flow. Inputs are changed by writing into the captured
    tensors in place.
    """
    device = torch.accelerator.current_accelerator()
    x = torch.zeros(size, device=device)
    stream = torch.Stream(device)
    try:
        graph = torch.accelerator.Graph()
        # Everything executed in the block on this stream is recorded, and also
        # runs once.
        with stream, graph:
            x += 1
    except (RuntimeError, NotImplementedError) as err:
        raise Unavailable(
            f"The {device.type} backend has no graph capture: {str(err).splitlines()[0][:120]}",
            "Graphs are implemented for CUDA and XPU.",
        ) from err
    after_capture = x[0].item()
    for _ in range(replays):
        graph.replay()
    torch.accelerator.synchronize()
    return {
        "device": str(device),
        "x[0] after capture (the block ran once)": after_capture,
        f"x[0] after {replays} replays": x[0].item(),
        "expected": 1.0 + replays,
    }


@demo("Pinned memory and non_blocking transfers")
def pinned_memory(megabytes: int = 64) -> dict[str, Any]:
    """Page-locked host memory lets a copy to the device run in the background.

    Ordinary (pageable) memory may be moved by the operating system, so the
    driver must first copy it to a staging area. Pinned memory can be handed to
    the device directly, and with non_blocking=True the call returns at once.
    """
    x = torch.zeros(megabytes * 2**18, dtype=torch.float32)  # 4 bytes each
    out: dict[str, Any] = {"x.is_pinned()": x.is_pinned()}
    if not torch.accelerator.is_available():
        # Pinning is done by the accelerator's host allocator, so there is
        # nothing to pin for without one. The rest of the demo needs a device.
        out["x.pin_memory() without an accelerator"] = _ask(x.pin_memory)
        out["note"] = "DataLoader(pin_memory=True) is likewise ignored on a CPU-only machine"
        return out

    device = torch.accelerator.current_accelerator()
    pinned = x.pin_memory()
    out["x.pin_memory().is_pinned()"] = pinned.is_pinned()

    def seconds(source: torch.Tensor, non_blocking: bool) -> tuple[float, float]:
        torch.accelerator.synchronize()
        start = time.perf_counter()
        moved = source.to(device, non_blocking=non_blocking)
        returned = time.perf_counter() - start
        # The copy is only known to be finished after a synchronize.
        torch.accelerator.synchronize()
        del moved
        return returned, time.perf_counter() - start

    for name, source, flag in (
        ("pageable, blocking", x, False),
        ("pinned, blocking", pinned, False),
        ("pinned, non_blocking", pinned, True),
    ):
        returned, finished = seconds(source, flag)
        out[f"{name}: call returned after ms"] = round(returned * 1e3, 3)
        out[f"{name}: copy finished after ms"] = round(finished * 1e3, 3)
    return out


@demo("A training step that runs on any device", slow=True, fast={"steps": 20})
def device_agnostic_training(
    steps: int = 150, device: str = "auto", writer: Any = None
) -> Iterator[dict[str, Any]]:
    """The portable pattern: pick the device once, move model and data, never name a backend."""
    target = pick_device(device)
    x, y = data.spirals(n=600, classes=3)
    model = nn.Sequential(
        nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 3)
    )
    # Create the optimizer after moving the model: it must hold the parameters
    # that live on the device.
    model.to(target)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    on_accelerator = target.type != "cpu"
    loop = fit(
        model,
        nn.functional.cross_entropy,
        optimizer,
        # Moving the dataset once beats moving every batch when it fits on the device.
        full_batch(x.to(target), y.to(target)),
        steps=steps,
        metrics={"accuracy": accuracy},
        writer=writer,
        device=target,
    )
    for record in loop:
        yield {
            "step": record.step,
            "loss": record.loss,
            "accuracy": record.metrics["accuracy"],
            "device": str(target),
            # The memory functions exist only for accelerators; guard, do not catch.
            "allocated MiB": _mb(torch.accelerator.memory_allocated()) if on_accelerator else 0.0,
        }


@demo("What each backend module reports here")
def backend_modules() -> list[dict[str, Any]]:
    """The queries of torch.cuda, torch.mps and torch.xpu that are safe on any machine.

    They never initialize a device runtime, so they can be called before forking
    worker processes and on machines without the hardware.
    """
    rows = []
    for name, module, built in (
        ("cuda", torch.cuda, torch.backends.cuda.is_built()),
        ("mps", torch.mps, torch.backends.mps.is_built()),
        ("xpu", torch.xpu, torch.xpu._is_compiled()),
    ):
        rows.append(
            {
                "module": f"torch.{name}",
                "compiled into this build": built,
                "is_available()": module.is_available(),
                "device_count()": module.device_count(),
                # CUDA and XPU start their runtime lazily, on first real use.
                "is_initialized()": _ask(module.is_initialized)
                if hasattr(module, "is_initialized")
                else "n/a",
                "is the current accelerator": str(torch.accelerator.current_accelerator()) == name,
            }
        )
    return rows


@demo("torch.cuda: devices and their properties", requires=("cuda",))
def cuda_devices() -> list[dict[str, Any]]:
    """One row per visible GPU: name, compute capability, memory and feature support."""
    rows = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        major, minor = torch.cuda.get_device_capability(index)
        free, total = torch.cuda.mem_get_info(index)
        # torch.cuda.device is the CUDA-only context manager that
        # torch.accelerator.device_index generalizes.
        with torch.cuda.device(index):
            current = torch.cuda.current_device()
        rows.append(
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "compute capability": f"{major}.{minor}",
                "total memory MiB": _mb(props.total_memory),
                "free MiB (all processes)": _mb(free),
                "total MiB (driver)": _mb(total),
                "multiprocessors": props.multi_processor_count,
                "current inside torch.cuda.device(index)": current,
                # The build must contain kernels for the card's architecture.
                "arch in this build": f"sm_{major}{minor}" in torch.cuda.get_arch_list(),
                "bf16 autocast supported": torch.cuda.is_bf16_supported(),
                "TF32 supported": torch.cuda.is_tf32_supported(),
                "runtime initialized": torch.cuda.is_initialized(),
            }
        )
    return rows


@demo("torch.cuda: the allocator in detail", requires=("cuda",))
def cuda_memory(megabytes: int = 32) -> dict[str, Any]:
    """memory_summary, memory_snapshot and the out-of-memory exception."""
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        keep = torch.empty(megabytes * 2**20, dtype=torch.uint8, device=device)
        scratch = torch.empty(megabytes * 2**20, dtype=torch.uint8, device=device)
    except torch.cuda.OutOfMemoryError as err:
        # The exception to catch when a batch may not fit. After catching it,
        # drop references and call empty_cache() before retrying smaller.
        raise Unavailable(f"The GPU has no room for this demo: {str(err)[:100]}") from err
    del scratch
    stats = torch.cuda.memory_stats()
    # One entry per segment the allocator obtained from the driver, each with
    # its blocks and whether they are in use: the raw data behind the summary.
    snapshot = torch.cuda.memory_snapshot()
    out = {
        "memory_allocated MiB": _mb(torch.cuda.memory_allocated()),
        "memory_reserved MiB": _mb(torch.cuda.memory_reserved()),
        "max_memory_allocated MiB": _mb(torch.cuda.max_memory_allocated()),
        # Reserved but unallocated memory is what fragmentation looks like.
        "cached and unused MiB": _mb(torch.cuda.memory_reserved() - torch.cuda.memory_allocated()),
        "allocation requests so far": stats.get("allocation.all.allocated"),
        "segments in memory_snapshot()": len(snapshot),
        "memory_summary()": torch.cuda.memory_summary(abbreviated=True),
    }
    del keep
    torch.cuda.empty_cache()
    return out


@demo("torch.cuda: streams and events", requires=("cuda",))
def cuda_streams(size: int = 1024) -> dict[str, Any]:
    """Run work on a second stream and time it with CUDA events."""
    x = torch.randn(size, size, device="cuda")
    side = torch.cuda.Stream()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # Work queued before the block is on the default stream; make the side
    # stream wait for it, or it could read x before it is filled.
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        start.record()
        y = x @ x
        end.record()
        inside = torch.cuda.current_stream() == side
    # Without this the timing would be read before the kernel has run.
    torch.cuda.synchronize()
    return {
        "current stream inside the block is the side stream": inside,
        "current stream afterwards is the default stream": torch.cuda.current_stream()
        == torch.cuda.default_stream(),
        "GPU milliseconds for the matmul": round(start.elapsed_time(end), 4),
        "end.query()": end.query(),
        "result is finite": bool(torch.isfinite(y).all()),
    }


@demo("torch.cuda: CUDA graphs", requires=("cuda",))
def cuda_graphs(batch: int = 16, replays: int = 5) -> dict[str, Any]:
    """Capture a model's forward pass as a CUDA graph and replay it (beta).

    One graph launch replaces hundreds of kernel launches, which helps most when
    the model is made of many small operators. The captured tensors are fixed:
    new inputs are copied into `static_input`, results are read from
    `static_output`.
    """
    torch.cuda.manual_seed_all(0)
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 8)).cuda().eval()
    static_input = torch.randn(batch, 64, device="cuda")

    graph = torch.cuda.CUDAGraph()
    with torch.no_grad():
        # Warm up on a side stream first: lazy initialization (cuBLAS handles,
        # allocator growth) must not happen during capture.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                model(static_input)
        torch.cuda.current_stream().wait_stream(side)
        with torch.cuda.graph(graph):
            static_output = model(static_input)

        errors = []
        for _ in range(replays):
            fresh = torch.randn(batch, 64, device="cuda")
            static_input.copy_(fresh)
            graph.replay()
            errors.append((static_output - model(fresh)).abs().max().item())

    # make_graphed_callables does warm-up and capture for you and returns a
    # callable that replays, including the backward pass for training.
    graphed = torch.cuda.make_graphed_callables(
        nn.Linear(64, 8).cuda(), (torch.randn(batch, 64, device="cuda"),)
    )
    sample = torch.randn(batch, 64, device="cuda")
    return {
        "replays": replays,
        "largest difference to the eager result": max(errors),
        "make_graphed_callables output shape": tuple(graphed(sample).shape),
    }


@demo("torch.cuda: NVTX ranges, Jiterator and TunableOp", requires=("cuda",))
def cuda_tools() -> dict[str, Any]:
    """Three smaller CUDA tools: profiler annotations, runtime-compiled kernels, tuned GEMMs."""
    nvtx = torch.cuda.nvtx
    x = torch.rand(8, device="cuda")
    # NVTX ranges show up as named spans in NVIDIA's profilers (Nsight Systems,
    # nvprof). Without one attached they cost almost nothing.
    nvtx.mark("demo start")
    nvtx.range_push("manual range")
    y = x * 2
    nvtx.range_pop()
    with nvtx.range("range for step {}", 1):
        y = y + 1

    # Jiterator (beta) compiles an elementwise CUDA kernel from a C++ snippet at
    # first use; broadcasting and type promotion come for free.
    code = "template <typename T> T scaled_sum(T a, T b, T alpha) { return a + alpha * b; }"
    scaled_sum = torch.cuda.jiterator._create_jit_fn(code, alpha=1.0)
    jit = scaled_sum(x, y, alpha=0.5)

    tunable = torch.cuda.tunable
    return {
        "nvtx": "one mark and two ranges were emitted",
        "jiterator matches a + 0.5 * b": bool(torch.allclose(jit, x + 0.5 * y)),
        # TunableOp picks the fastest GEMM implementation per shape and stores
        # the choice in a CSV file. It is used on ROCm (AMD) builds; elsewhere
        # the switches exist and stay off.
        "tunable.is_enabled()": tunable.is_enabled(),
        "tunable.tuning_is_enabled()": tunable.tuning_is_enabled(),
        "tunable.get_filename()": tunable.get_filename(),
    }


@demo("Understanding CUDA memory usage: allocation history", requires=("cuda",))
def cuda_memory_history(megabytes: int = 8) -> dict[str, Any]:
    """Record every allocation with its stack trace and save a snapshot file.

    The file is what you drag into https://docs.pytorch.org/memory_viz to see
    which line of code owns which block over time: the tool for "where did my
    GPU memory go".
    """
    memory = torch.cuda.memory
    # max_entries bounds the history; without it a long run records forever.
    memory._record_memory_history(max_entries=10_000)
    try:
        a = torch.empty(megabytes * 2**20, dtype=torch.uint8, device="cuda")
        b = a.float().mean()
        del a
        snapshot = memory._snapshot()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "snapshot.pickle"
            memory._dump_snapshot(str(path))
            size = path.stat().st_size
    finally:
        # enabled=None switches recording off again; it is process-wide.
        memory._record_memory_history(enabled=None)
    traces = snapshot["device_traces"][0]
    return {
        "segments": len(snapshot["segments"]),
        "trace entries on device 0": len(traces),
        "actions seen": sorted({t["action"] for t in traces}),
        "snapshot file bytes": size,
        "mean of the tensor": b.item(),
        "how to view": "open https://docs.pytorch.org/memory_viz and drop the pickle file",
    }


@demo("torch.mps: Apple silicon", requires=("mps",))
def mps_backend(megabytes: int = 16) -> dict[str, Any]:
    """Memory queries, the signpost profiler and a custom Metal shader."""
    mps = torch.mps
    mps.manual_seed(0)
    x = torch.rand(megabytes * 2**18, device="mps")
    out = {
        "device_count()": mps.device_count(),
        # Memory held by tensors, versus everything Metal allocated for the
        # process (which includes cached buffers).
        "current_allocated_memory MiB": _mb(mps.current_allocated_memory()),
        "driver_allocated_memory MiB": _mb(mps.driver_allocated_memory()),
        "recommended_max_memory MiB": _mb(mps.recommended_max_memory()),
    }
    # Emits OS signposts that Instruments shows on a timeline; nothing comes
    # back to Python.
    with mps.profiler.profile(mode="interval", wait_until_completed=False):
        total = x.sum()
    # MPS runs asynchronously too: wait before reading the clock or freeing.
    mps.synchronize()
    out["sum is finite"] = bool(torch.isfinite(total))

    # compile_shader builds Metal compute kernels from source and exposes each
    # kernel as a method.
    library = mps.compile_shader(
        "kernel void full(device float* out, constant float& val, "
        "uint idx [[thread_position_in_grid]]) { out[idx] = val; }"
    )
    filled = torch.zeros(16, device="mps")
    library.full(filled, 3.5)
    out["shader filled the tensor with 3.5"] = bool((filled == 3.5).all())
    del x
    mps.empty_cache()
    out["driver_allocated_memory MiB after empty_cache"] = _mb(mps.driver_allocated_memory())
    return out


@demo("torch.xpu: Intel GPUs", requires=("xpu",))
def xpu_backend(megabytes: int = 16) -> dict[str, Any]:
    """Device and memory queries of the XPU backend, which mirrors torch.cuda."""
    xpu = torch.xpu
    index = xpu.current_device()
    props = xpu.get_device_properties(index)
    x = torch.empty(megabytes * 2**20, dtype=torch.uint8, device="xpu")
    # XPU queues work like CUDA does: wait before reading memory numbers.
    xpu.synchronize()
    free, total = xpu.mem_get_info(index)
    out = {
        "device_count()": xpu.device_count(),
        "current_device()": index,
        "get_device_name()": xpu.get_device_name(index),
        "properties": str(props)[:300],
        "memory_allocated MiB": _mb(xpu.memory_allocated()),
        "memory_reserved MiB": _mb(xpu.memory_reserved()),
        "free MiB": _mb(free),
        "total MiB": _mb(total),
    }
    del x
    xpu.empty_cache()
    out["memory_reserved MiB after empty_cache"] = _mb(xpu.memory_reserved())
    return out


@demo("Changing GPU backend flags for a block")
def gpu_backend_switches() -> dict[str, Any]:
    """Set cuDNN and attention-kernel flags temporarily and restore them.

    The flags can be set on any machine (they are plain settings), which makes it
    possible to show the mechanics here; their effect needs a CUDA device. The
    table of all flags and their meaning is in core/40.
    """
    cudnn, cuda = torch.backends.cudnn, torch.backends.cuda
    before = (cudnn.benchmark, cudnn.deterministic)
    # cudnn.flags sets several flags for a block and restores them on exit:
    # benchmark mode for a fixed-shape training loop, say, without changing the
    # rest of the program.
    with cudnn.flags(enabled=True, benchmark=True, deterministic=False):
        inside = (cudnn.benchmark, cudnn.deterministic)

    # The four implementations of scaled_dot_product_attention each have a
    # switch (beta). Turning one off is how you find out which one misbehaves.
    kernels = {
        "flash": (cuda.flash_sdp_enabled, cuda.enable_flash_sdp),
        "mem_efficient": (cuda.mem_efficient_sdp_enabled, cuda.enable_mem_efficient_sdp),
        "math": (cuda.math_sdp_enabled, cuda.enable_math_sdp),
        "cudnn": (cuda.cudnn_sdp_enabled, cuda.enable_cudnn_sdp),
    }
    toggled = {}
    for name, (is_enabled, enable) in kernels.items():
        saved = is_enabled()
        try:
            enable(False)
            toggled[name] = is_enabled()
        finally:
            enable(saved)

    # Ask in advance whether a fused kernel accepts these inputs. The arguments
    # are query, key, value, mask, dropout, is_causal, enable_gqa.
    q = torch.randn(2, 4, 8, 16, device=pick_device())
    params = cuda.SDPAParams(q, q, q, None, 0.0, False, False)
    return {
        "cudnn (benchmark, deterministic) before": before,
        "inside cudnn.flags(benchmark=True)": inside,
        "after the block": (cudnn.benchmark, cudnn.deterministic),
        "sdp kernels enabled after enable_*(False)": toggled,
        "sdp kernels enabled after restoring": {k: v[0]() for k, v in kernels.items()},
        "is_flash_attention_available()": cuda.is_flash_attention_available(),
        "can_use_flash_attention(params)": cuda.can_use_flash_attention(params),
        "can_use_efficient_attention(params)": cuda.can_use_efficient_attention(params),
        "can_use_cudnn_attention(params)": cuda.can_use_cudnn_attention(params),
    }
