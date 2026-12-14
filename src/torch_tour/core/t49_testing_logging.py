"""core/49 · Testing, monitoring and logging.

Numerical code is never exactly equal twice, so tests need a comparison that
knows how much difference each dtype allows: torch.testing.assert_close, with
make_tensor to build inputs that cover the awkward cases. torch.monitor
aggregates metrics cheaply inside hot loops and hands them to event handlers,
and torch._logging lets you switch on the internal logs of torch.compile, one
component or artifact at a time.

Docs: https://docs.pytorch.org/docs/2.15/testing.html
      https://docs.pytorch.org/docs/2.15/monitor.html
      https://docs.pytorch.org/docs/2.15/logging.html
"""

from __future__ import annotations

import contextlib
import datetime
import gc
import io
import logging
import math
import os
import re
import tempfile
import time
import warnings
from collections import Counter
from collections.abc import Iterator
from typing import Any

import torch
import torch._logging
import torch.monitor
from torch.testing import assert_close, make_tensor

from torch_tour.env import Unavailable, pick_device
from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/49",
    title="Testing, monitoring and logging",
    summary=(
        "Compare tensors with dtype-aware tolerances and readable failure messages, "
        "generate test inputs with make_tensor, aggregate metrics in windows with "
        "torch.monitor, and capture torch.compile's internal logs with torch._logging."
    ),
    apis=(
        Api("torch.testing.assert_close"),
        Api("torch.testing.make_tensor"),
        Api("torch.monitor.Event", stability="prototype"),
        Api("torch.monitor.log_event", stability="prototype"),
        Api("torch.monitor.register_event_handler", stability="prototype"),
        Api("torch.monitor.unregister_event_handler", stability="prototype"),
        Api("torch.monitor.EventHandlerHandle", stability="prototype"),
        Api("torch.monitor.data_value_t", stability="prototype"),
        Api("torch.monitor.Stat", stability="prototype"),
        Api("torch.monitor.Stat.add", stability="prototype"),
        Api("torch.monitor.Stat.get", stability="prototype"),
        Api("torch.monitor.Stat.count", stability="prototype"),
        Api("torch.monitor.Aggregation", stability="prototype"),
        Api("torch.monitor.TensorboardEventHandler", stability="prototype"),
        Api("torch._logging.set_logs", stability="beta"),
        Api("torch.set_warn_always"),
        Api("torch.is_warn_always_enabled"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/testing.html",
        "https://docs.pytorch.org/docs/2.15/monitor.html",
        "https://docs.pytorch.org/docs/2.15/logging.html",
    ),
)


def _outcome(check: Any) -> str:
    """Run one assert_close call and describe what happened in one string."""
    try:
        check()
        return "passes"
    except (AssertionError, TypeError, ValueError) as err:
        return f"{type(err).__name__}: {str(err).strip()}"


# ---------------------------------------------------------------------------
# torch.testing
# ---------------------------------------------------------------------------

_ALLOWED = re.compile(r"\(up to ([0-9.e+-]+) allowed\)")


@demo("assert_close: default tolerances per dtype")
def default_tolerances() -> list[dict[str, Any]]:
    """Read the default rtol and atol of each dtype from assert_close itself.

    The failure message states the allowance it used, so comparing 0 with 1
    reveals the defaults without relying on a private table.
    """
    dtypes = [
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.complex32,
        torch.complex64,
        torch.complex128,
        torch.int64,
        torch.bool,
    ]
    rows = []
    for dtype in dtypes:
        with warnings.catch_warnings():
            # complex32 is experimental and warns on creation; not our point here.
            warnings.filterwarnings("ignore", message="ComplexHalf support is experimental")
            zero, one = torch.zeros(1, dtype=dtype), torch.ones(1, dtype=dtype)
            message = _outcome(lambda one=one, zero=zero: assert_close(one, zero))
        allowed = _ALLOWED.findall(message)
        rows.append(
            {
                "dtype": str(dtype).removeprefix("torch."),
                # Integer and bool tensors have no tolerance at all: the message
                # says "not equal" instead of "not close" and states no limit.
                "atol": float(allowed[0]) if allowed else 0.0,
                "rtol": float(allowed[1]) if allowed else 0.0,
                "message says": message.splitlines()[0].removeprefix("AssertionError: "),
                # The spacing of floats near 1, for comparison: every default
                # rtol is at least this large, so results that differ only by
                # rounding in the last bit pass.
                "eps": torch.finfo(dtype).eps if dtype.is_floating_point else "",
            }
        )
    return rows


@demo("The rule: |actual - expected| <= atol + rtol * |expected|")
def tolerance_rule(rtol: float = 1.3e-6, atol: float = 1e-5, seed: int = 0) -> dict[str, Any]:
    """Test many (expected, difference) pairs and record which pass.

    Near zero only atol matters, so tiny values pass even when they are off by
    100 %. For large values rtol takes over, and the allowed absolute error
    grows with the value.
    """
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for exponent in range(-7, 7):
        expected = 10.0**exponent * (1 + torch.rand(1, generator=gen).item())
        for factor in (1e-8, 1e-6, 1e-4, 1e-2):
            # Differences scaled both relative to the value and absolutely,
            # so both sides of the boundary appear at every magnitude.
            for difference in (factor * expected, factor):
                # float64 for both, so the comparison is not limited by the
                # resolution of the dtype itself.
                actual = torch.tensor(expected + difference, dtype=torch.float64)
                target = torch.tensor(expected, dtype=torch.float64)
                passed = _outcome(
                    lambda a=actual, b=target: assert_close(a, b, rtol=rtol, atol=atol)
                )
                rows.append(
                    {
                        "expected": expected,
                        "difference": abs(actual - target).item(),
                        "close": passed == "passes",
                    }
                )
    return {
        "rtol": rtol,
        "atol": atol,
        "pairs": rows,
        "passed": sum(r["close"] for r in rows),
        "failed": sum(not r["close"] for r in rows),
        # rtol and atol come as a pair: passing only one is an error.
        "rtol alone": _outcome(lambda: assert_close(1.0, 1.0, rtol=0.1)),
    }


@demo("assert_close: what else is compared")
def assert_close_checks() -> list[dict[str, str]]:
    """Every check besides the values, each shown failing and then relaxed.

    Defaults are strict on purpose: a float64 result where float32 was
    expected, or a tensor on the wrong device, is usually a bug even when the
    numbers agree.
    """
    x = torch.arange(6.0).reshape(2, 3)
    # Same values, transposed memory: strides (1, 2) instead of (3, 1).
    x_t_layout = x.t().contiguous().t()
    nan = torch.tensor([1.0, math.nan])
    # The meta device has shapes and dtypes but no data, so assert_close
    # compares only attributes. It stands in for a second device on CPU-only
    # machines; on a GPU machine the same rule applies to cuda vs cpu.
    meta = x.to("meta")
    cases = [
        ("dtype: float64 vs float32", lambda **kw: assert_close(x.double(), x, **kw)),
        ("device: meta vs cpu", lambda **kw: assert_close(meta, x, **kw)),
        ("layout: sparse COO vs strided", lambda **kw: assert_close(x.to_sparse(), x, **kw)),
        ("stride: (1, 2) vs (3, 1)", lambda **kw: assert_close(x_t_layout, x, **kw)),
        ("NaN in both", lambda **kw: assert_close(nan, nan.clone(), **kw)),
        ("Python int vs float", lambda **kw: assert_close(1, 1.0, **kw)),
        (
            "Parameter vs Tensor",
            lambda **kw: assert_close(torch.nn.Parameter(x), x, **kw),
        ),
    ]
    relax = [
        {"check_dtype": False},
        {"check_device": False},
        {"check_layout": False},
        # check_stride is the one check that is off by default.
        {"check_stride": True},
        {"equal_nan": True},
        {"check_dtype": False},
        {"allow_subclasses": False},
    ]
    rows = []
    for (name, check), options in zip(cases, relax, strict=True):
        option = ", ".join(f"{k}={v}" for k, v in options.items())
        rows.append(
            {
                "case": name,
                "default": _outcome(check),
                "with": option,
                "result": _outcome(lambda check=check, options=options: check(**options)),
            }
        )
    # Containers are compared element by element: the container types may
    # differ, but lengths and keys must match.
    rows.append(
        {
            "case": "dict of list vs dict of tuple",
            "default": _outcome(lambda: assert_close({"a": x, "b": [1.0]}, {"b": (1.0,), "a": x})),
            "with": "",
            "result": "",
        }
    )
    rows.append(
        {
            "case": "shapes (2, 2) vs (2, 3)",
            "default": _outcome(lambda: assert_close(x[:, :2], x)),
            "with": "",
            "result": "never relaxed: shapes must always match",
        }
    )
    return rows


@demo("A readable mismatch message")
def mismatch_message(wrong: int = 3, size: int = 100, error: float = 1e-3) -> dict[str, Any]:
    """What assert_close prints when a few elements are off.

    It counts the mismatches and points to the worst absolute and relative
    error, which says more than "False" from torch.allclose.
    """
    gen = torch.Generator().manual_seed(0)
    expected = torch.randn(size, generator=gen)
    actual = expected.clone()
    positions = torch.randperm(size, generator=gen)[:wrong]
    actual[positions] += error
    default = _outcome(lambda: assert_close(actual, expected))
    # msg can be a string (replaces the message) or a callable (wraps it), the
    # place to add context such as which input or seed failed.
    wrapped = _outcome(
        lambda: assert_close(actual, expected, msg=lambda text: f"seed 0, size {size}\n\n{text}")
    )
    return {
        "perturbed positions": sorted(positions.tolist()),
        "torch.allclose(actual, expected)": torch.allclose(actual, expected),
        "assert_close message": default,
        "with msg=callable": wrapped,
    }


@demo("make_tensor: test inputs with the awkward cases built in")
def make_tensor_options(
    dtype: str = "float32", low: float | None = None, high: float | None = None
) -> dict[str, Any]:
    """Random tensors for tests, with switches for the cases that break code.

    Unlike torch.rand, make_tensor picks a sensible range per dtype, can make
    the result non-contiguous, can avoid zeros (for division tests), and
    clamps limits to what the dtype can represent.
    """
    device = pick_device()
    torch_dtype = getattr(torch, dtype)
    # make_tensor takes no generator; seeding the global RNG is the only way to
    # make it repeatable.
    torch.manual_seed(0)
    sample = make_tensor(1000, dtype=torch_dtype, device=device, low=low, high=high)
    out: dict[str, Any] = {
        "device": str(device),
        # For complex dtypes the real and imaginary parts each get the range.
        "min": (sample.real if sample.is_complex() else sample).min().item(),
        "max": (sample.real if sample.is_complex() else sample).max().item(),
        "first values": sample[:6].tolist(),
    }
    # noncontiguous=True: same values, but laid out with gaps in memory, so
    # code that silently assumes contiguity fails in the test, not in production.
    strided = make_tensor(3, 4, dtype=torch_dtype, device=device, noncontiguous=True)
    out["noncontiguous: is_contiguous()"] = strided.is_contiguous()
    out["noncontiguous: stride()"] = strided.stride()
    channels_last = make_tensor(
        2, 3, 4, 4, dtype=torch_dtype, device=device, memory_format=torch.channels_last
    )
    out["memory_format=channels_last: stride()"] = channels_last.stride()
    no_zero = make_tensor(1000, dtype=torch_dtype, device=device, low=0, high=2, exclude_zero=True)
    out["exclude_zero: zeros left"] = int((no_zero == 0).sum())
    if torch_dtype != torch.bool:
        # Zeros are replaced with 1 for integers and with finfo.tiny for floats.
        out["exclude_zero: smallest |value|"] = no_zero.abs().min().item()
    if torch_dtype.is_floating_point or torch_dtype.is_complex:
        grad = make_tensor(3, dtype=torch_dtype, device=device, requires_grad=True)
        out["requires_grad=True: is a leaf"] = grad.is_leaf and grad.requires_grad
    else:
        out["requires_grad=True"] = _outcome(
            lambda: make_tensor(3, dtype=torch_dtype, device=device, requires_grad=True)
        )
    out["noncontiguous and memory_format together"] = _outcome(
        lambda: make_tensor(
            2,
            3,
            4,
            4,
            dtype=torch_dtype,
            device=device,
            noncontiguous=True,
            memory_format=torch.channels_last,
        )
    )
    return out


@demo("Things not to use")
def testing_replacements() -> list[dict[str, str]]:
    """Older or internal comparison helpers, and what replaces them."""
    return [
        {
            "instead of": "torch.testing.assert_allclose",
            "use": "torch.testing.assert_close",
            # Deprecated since 1.12: equal_nan=True by default and no dtype or
            # device checks, which hid real bugs.
            "why": "deprecated since 1.12; looser defaults (NaN equal, no dtype check)",
        },
        {
            "instead of": "torch.allclose in a test",
            "use": "torch.testing.assert_close",
            "why": "allclose returns a bool and says nothing about which element failed",
        },
        {
            "instead of": "torch.testing.FileCheck",
            "use": "string checks on the text you want to inspect",
            # It exists in the package but is not on the torch.testing page;
            # it checks TorchScript IR text, which this project does not use.
            "why": "undocumented; built to check TorchScript graph text",
        },
        {
            "instead of": "functools.partial(assert_close, rtol=0, atol=0)",
            "use": "exactly that, when you mean equality",
            "why": "the docs recommend partial() for project-wide settings",
        },
    ]


# ---------------------------------------------------------------------------
# torch.monitor (prototype)
# ---------------------------------------------------------------------------


@demo("torch.monitor: events and handlers")
def monitor_events(epochs: int = 3) -> dict[str, Any]:
    """Log structured events and receive them in a handler.

    log_event does nothing by itself: it calls every registered handler, in
    the calling thread. A handler is where events go to a file, a dashboard or
    a metrics service.
    """
    received: list[torch.monitor.Event] = []
    handle = torch.monitor.register_event_handler(received.append)
    try:
        start = datetime.datetime.now()
        for epoch in range(epochs):
            # data values must be data_value_t: str, float, int or bool.
            event = torch.monitor.Event(
                name="train.epoch",
                timestamp=start + datetime.timedelta(seconds=epoch),
                data={"epoch": epoch, "loss": 1.0 / (epoch + 1), "phase": "train", "best": True},
            )
            torch.monitor.log_event(event)
    finally:
        # Handlers are process-wide; an unregistered handler never leaks into
        # the next demo.
        torch.monitor.unregister_event_handler(handle)
    after = len(received)
    torch.monitor.log_event(
        torch.monitor.Event(name="ignored", timestamp=datetime.datetime.now(), data={})
    )
    return {
        # The handle is the only way to unregister; it cannot be built by hand.
        "handle is an EventHandlerHandle": isinstance(handle, torch.monitor.EventHandlerHandle),
        "events received": [
            {"name": e.name, "seconds": (e.timestamp - start).total_seconds(), **e.data}
            for e in received
        ],
        "data types after the round trip": {
            k: type(v).__name__ for k, v in received[0].data.items()
        },
        "received after unregister": len(received) - after,
        "data_value_t": torch.monitor.data_value_t.__doc__.strip(),
    }


_AGGREGATIONS = [
    torch.monitor.Aggregation.MEAN,
    torch.monitor.Aggregation.MIN,
    torch.monitor.Aggregation.MAX,
    torch.monitor.Aggregation.SUM,
    torch.monitor.Aggregation.COUNT,
    torch.monitor.Aggregation.VALUE,
]


@demo("torch.monitor.Stat: aggregate in time windows")
def monitor_stat_windows(
    window_ms: int = 25, samples: int = 60, interval_ms: float = 2.0, seed: int = 0
) -> dict[str, Any]:
    """Add a noisy value every few milliseconds and see what each window reports.

    A Stat keeps running aggregates instead of the values, so add() is cheap
    enough for a hot loop. The window is wall-clock time; a window is logged
    by the first add() after it has expired, and the rest when the Stat is
    destroyed.
    """
    gen = torch.Generator().manual_seed(seed)
    received: list[torch.monitor.Event] = []
    handle = torch.monitor.register_event_handler(received.append)
    added = []
    try:
        start = time.perf_counter()
        created = datetime.datetime.now()
        stat = torch.monitor.Stat(
            "latency_ms", _AGGREGATIONS, datetime.timedelta(milliseconds=window_ms)
        )
        name = stat.name
        counts = []
        for i in range(samples):
            # A slow drift plus noise, like a step time that creeps up.
            value = 10 + 0.1 * i + torch.randn(1, generator=gen).item()
            stat.add(value)
            added.append({"t ms": (time.perf_counter() - start) * 1e3, "value": value})
            counts.append(stat.count)
            time.sleep(interval_ms / 1e3)
        # get() returns the aggregates of the last window that was logged
        # (zeros before the first), not of the window in progress.
        last_logged = {agg.name: v for agg, v in stat.get().items()}
        in_progress = stat.count
        # Destroying the Stat logs the partial window that is still open.
        del stat
        gc.collect()
    finally:
        torch.monitor.unregister_event_handler(handle)
    windows = []
    previous_end = 0.0
    for event in received:
        end = (event.timestamp - created).total_seconds() * 1e3
        data = {k.removeprefix(f"{name}."): v for k, v in event.data.items()}
        windows.append({"start ms": previous_end, "end ms": end, **data})
        previous_end = end
    return {
        "samples": added,
        "windows": windows,
        "event name": received[0].name if received else "",
        "keys in each event": sorted(received[0].data) if received else [],
        "stat.count after each add": counts,
        "stat.get()": last_logged,
        "values in the open window": in_progress,
    }


@demo("Stat with max_samples")
def monitor_max_samples(max_samples: int = 3, adds: int = 8) -> dict[str, Any]:
    """Cap how many values one window takes, so windows stay comparable."""
    received: list[torch.monitor.Event] = []
    handle = torch.monitor.register_event_handler(received.append)
    try:
        # A long window: nothing would be logged by time during this demo.
        stat = torch.monitor.Stat(
            "capped",
            [torch.monitor.Aggregation.COUNT, torch.monitor.Aggregation.SUM],
            datetime.timedelta(seconds=60),
            max_samples=max_samples,
        )
        trace = []
        for value in range(adds):
            stat.add(value)
            trace.append({"add": value, "count": stat.count, "events so far": len(received)})
        del stat
        gc.collect()
    finally:
        torch.monitor.unregister_event_handler(handle)
    return {
        "trace": trace,
        # Reaching max_samples logs the window right away; later adds in the
        # same window are dropped.
        "logged": [dict(e.data) for e in received],
    }


@demo("TensorboardEventHandler")
def monitor_tensorboard(writer: Any = None, samples: int = 30) -> dict[str, Any]:
    """Send Stat windows to TensorBoard as scalars.

    The handler writes only Stat events ("torch.monitor.Stat"); other events
    are ignored. Without a writer the demo uses a temporary run dir and reads
    the scalars back.
    """
    from torch.utils.tensorboard import SummaryWriter

    with contextlib.ExitStack() as stack:
        if writer is None:
            folder = stack.enter_context(tempfile.TemporaryDirectory())
            writer = SummaryWriter(log_dir=folder)
            stack.callback(writer.close)
        handle = torch.monitor.register_event_handler(torch.monitor.TensorboardEventHandler(writer))
        try:
            stat = torch.monitor.Stat(
                "step_time_ms",
                [torch.monitor.Aggregation.MEAN, torch.monitor.Aggregation.MAX],
                datetime.timedelta(milliseconds=10),
            )
            for i in range(samples):
                stat.add(5.0 + (i % 7))
                time.sleep(0.001)
            del stat
            gc.collect()
            torch.monitor.log_event(
                torch.monitor.Event("not.a.stat", datetime.datetime.now(), {"x": 1.0})
            )
        finally:
            torch.monitor.unregister_event_handler(handle)
        writer.flush()
        scalars = _read_scalars(writer.log_dir)
    return {
        "tags": sorted(scalars),
        "points per tag": {tag: len(points) for tag, points in scalars.items()},
        # The handler passes a walltime but no step, so every point lands on
        # step 0; TensorBoard's "relative" or "wall" x-axis shows them apart.
        "steps used": sorted({step for points in scalars.values() for step, _ in points}),
        "step_time_ms.mean": [v for _, v in scalars.get("step_time_ms.mean", [])],
    }


def _read_scalars(log_dir: str) -> dict[str, list[tuple[int, float]]]:
    """Read every scalar of a TensorBoard run back, as {tag: [(step, value)]}."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    accumulator = EventAccumulator(str(log_dir))
    accumulator.Reload()
    return {
        tag: [(s.step, s.value) for s in accumulator.Scalars(tag)]
        for tag in accumulator.Tags()["scalars"]
    }


# ---------------------------------------------------------------------------
# torch._logging (beta)
# ---------------------------------------------------------------------------


class _ListHandler(logging.Handler):
    """Collects log records in a list instead of printing them."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


# torch registers these loggers with propagate=False, so a handler on the root
# logger would see nothing. Artifact loggers (named like
# torch._dynamo.guards.__guards) propagate to their component's logger.
_CAPTURED_LOGGERS = (
    "torch",
    "torch._dynamo",
    "torch._functorch._aot_autograd",
    "torch._inductor",
    "torch.fx.experimental.symbolic_shapes",
)


@contextlib.contextmanager
def _torch_logs(**settings: Any) -> Iterator[_ListHandler]:
    """Apply set_logs(**settings) for one block, collect what is logged, then put
    the previous configuration back."""
    if os.environ.get("TORCH_LOGS"):
        # While TORCH_LOGS is set, set_logs() only warns and does nothing, so
        # the demo could neither change nor restore anything.
        raise Unavailable(
            "TORCH_LOGS is set in the environment, which overrides torch._logging.set_logs.",
            "Unset TORCH_LOGS to run this demo.",
        )
    # There is no public getter for the current settings, and set_logs()
    # without arguments resets to the defaults rather than to what the reader
    # had configured. The state lives in a private object; it is copied here
    # only to be able to restore it.
    from torch._logging import _internal

    saved_levels = dict(_internal.log_state.log_qname_to_level)
    saved_artifacts = set(_internal.log_state.artifact_names)
    handler = _ListHandler()
    loggers = [logging.getLogger(name) for name in _CAPTURED_LOGGERS]
    for logger in loggers:
        logger.addHandler(handler)
    try:
        # torch's own handlers write to stderr as well; that copy is discarded.
        with contextlib.redirect_stderr(io.StringIO()):
            torch._logging.set_logs(**settings)
            yield handler
    finally:
        for logger in loggers:
            logger.removeHandler(handler)
        torch._logging.set_logs()
        if saved_levels or saved_artifacts:
            _internal.log_state.log_qname_to_level.update(saved_levels)
            _internal.log_state.artifact_names.update(saved_artifacts)
            _internal._init_logs()


def _describe(record: logging.LogRecord) -> dict[str, str]:
    logger, _, artifact = record.name.partition(".__")
    first = record.getMessage().strip().splitlines()
    return {
        "logger": logger,
        # Artifact records come from a child logger whose name ends in
        # .__<artifact>; component records carry no artifact.
        "artifact": artifact,
        "level": record.levelname,
        "first line": first[0][:120] if first else "",
    }


# How TORCH_LOGS spells a component's level: +name is DEBUG, -name is ERROR.
_LEVEL_PREFIX = {"DEBUG": "+", "INFO": "", "ERROR": "-"}


@demo(
    "torch._logging.set_logs: capture compile logs",
    slow=True,
    fast={"artifacts": ("guards", "recompiles")},
)
def capture_compile_logs(
    dynamo_level: str = "INFO",
    artifacts: tuple[str, ...] = ("guards", "recompiles", "graph_code"),
) -> dict[str, Any]:
    """Turn on a component level and some artifacts, compile a function three
    times, and collect the records in a list through a logging handler.

    Components (dynamo, aot, inductor, ...) take a logging level; artifacts
    (guards, graph_code, recompiles, ...) are switched on with True.
    """

    def f(x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x) * 2

    level = getattr(logging, dynamo_level)
    if dynamo_level not in _LEVEL_PREFIX:
        raise ValueError(f"dynamo_level must be one of {sorted(_LEVEL_PREFIX)}")
    try:
        with _torch_logs(dynamo=level, **dict.fromkeys(artifacts, True)) as handler:
            # backend="eager" needs no C++ compiler: dynamo still traces and
            # guards, it just runs the captured graph as it is.
            compiled = torch.compile(f, backend="eager")
            compiled(torch.ones(3))
            # New dtype, then new shape: each call fails a guard and recompiles.
            compiled(torch.ones(3, dtype=torch.float64))
            compiled(torch.ones(5))
    finally:
        torch.compiler.reset()
    rows = [_describe(r) for r in handler.records]
    return {
        "records": rows,
        "per source": dict(
            Counter(f"artifact: {r['artifact']}" if r["artifact"] else r["logger"] for r in rows)
        ),
        "equivalent TORCH_LOGS": ",".join([_LEVEL_PREFIX[dynamo_level] + "dynamo", *artifacts]),
    }


def _torch_logs_to_settings(setting: str) -> dict[str, Any]:
    """Translate a TORCH_LOGS string into set_logs keyword arguments, following
    the documented rules: "+name" is DEBUG, "name" INFO, "-name" ERROR for a
    component; an artifact name means True (a prefix is ignored)."""
    artifacts = {
        "guards",
        "recompiles",
        "graph_code",
        "graph",
        "graph_breaks",
        "bytecode",
        "aot_graphs",
        "output_code",
    }
    settings: dict[str, Any] = {}
    for item in filter(None, (part.strip() for part in setting.split(","))):
        name = item.lstrip("+-")
        if name in artifacts:
            settings[name] = True
        else:
            prefix = item[0] if item[0] in "+-" else ""
            settings[name] = {"+": logging.DEBUG, "": logging.INFO, "-": logging.ERROR}[prefix]
    return settings


@demo("TORCH_LOGS syntax and what it sets")
def torch_logs_syntax(setting: str = "+dynamo,aot,guards") -> dict[str, Any]:
    """The environment variable and set_logs say the same thing in two notations.

    TORCH_LOGS is read when torch is imported and wins over set_logs, so it is
    the tool for scripts you do not want to edit; set_logs is for code.
    """
    settings = _torch_logs_to_settings(setting)
    # One logger per component is enough to see the effect: the component's
    # other loggers get the same level.
    probes = {
        "dynamo": "torch._dynamo",
        "aot": "torch._functorch._aot_autograd",
        "inductor": "torch._inductor",
    }
    # getEffectiveLevel, not .level: torch sets the component's top logger
    # and leaves the loggers below it at NOTSET, so they inherit.
    with _torch_logs(**settings):
        levels = {
            component: logging.getLevelName(logging.getLogger(name).getEffectiveLevel())
            for component, name in probes.items()
        }
    after = {
        component: logging.getLevelName(logging.getLogger(name).getEffectiveLevel())
        for component, name in probes.items()
    }
    return {
        "TORCH_LOGS": setting,
        "set_logs(...)": ", ".join(
            f"{k}={v}" if isinstance(v, bool) else f"{k}=logging.{logging.getLevelName(v)}"
            for k, v in settings.items()
        ),
        "effective levels while set": levels,
        "effective levels after restoring": after,
        "rules": [
            "+component: DEBUG (more output)",
            "component: INFO",
            "-component: ERROR (less output)",
            "artifact: on (a + or - prefix makes no difference)",
            "all: every component at once, e.g. TORCH_LOGS=+all",
            "a module name (e.g. my.module) works too and sets that logger",
        ],
    }


# ---------------------------------------------------------------------------
# Warnings that fire once
# ---------------------------------------------------------------------------


@demo("torch.set_warn_always")
def warn_always(calls: int = 3) -> dict[str, Any]:
    """Many warnings from torch's C++ core fire once per process. set_warn_always
    makes them fire on every call, which is what you want in tests that check
    for a warning."""
    x = torch.ones(2, 3, 4)

    def count_warnings() -> int:
        # Python's own filter would also hide repeats; "always" takes it out
        # of the picture so only torch's once-per-process rule is measured.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(calls):
                # .T on a 3-D tensor is deprecated: a C++ warning that fires once.
                _ = x.T
        return len(caught)

    previous = torch.is_warn_always_enabled()
    try:
        torch.set_warn_always(False)
        once = count_warnings()
        torch.set_warn_always(True)
        enabled = torch.is_warn_always_enabled()
        always = count_warnings()
    finally:
        torch.set_warn_always(previous)
    return {
        "calls": calls,
        # 1 the first time in a process, 0 afterwards: the flag is global.
        "warnings with warn_always off": once,
        "is_warn_always_enabled() while on": enabled,
        "warnings with warn_always on": always,
        "restored to": torch.is_warn_always_enabled(),
    }
