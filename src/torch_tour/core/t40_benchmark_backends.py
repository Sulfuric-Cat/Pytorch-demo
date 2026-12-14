"""core/40 · Benchmarking, threads and backends.

A timing is only worth something when it is measured correctly, on a known
number of threads, with known libraries underneath. This topic covers the
benchmark tools that get the measurement right and the switches (threads, BLAS
and convolution backends, precision flags, environment variables) that decide
what is being measured.

Docs: https://docs.pytorch.org/docs/2.15/benchmark_utils.html
      https://docs.pytorch.org/docs/2.15/backends.html
      https://docs.pytorch.org/docs/2.15/config_mod.html
      https://docs.pytorch.org/docs/2.15/torch_environment_variables.html
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import os
import re
import statistics
import sys
import tempfile
import time
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils import collect_env
from torch.utils.benchmark import Compare, FuzzedParameter, FuzzedTensor, Fuzzer, Timer

from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/40",
    title="Benchmarking, threads and backends",
    summary=(
        "Time code correctly with torch.utils.benchmark, control CPU threads, and read "
        "the backend, build and environment settings that decide how fast this machine runs."
    ),
    apis=(
        Api("torch.utils.benchmark.Timer"),
        Api("torch.utils.benchmark.Timer.timeit"),
        Api("torch.utils.benchmark.Timer.blocked_autorange"),
        Api("torch.utils.benchmark.Timer.adaptive_autorange"),
        Api("torch.utils.benchmark.Timer.collect_callgrind"),
        Api("torch.utils.benchmark.Measurement"),
        Api("torch.utils.benchmark.Compare"),
        Api("torch.utils.benchmark.Compare.trim_significant_figures"),
        Api("torch.utils.benchmark.Compare.colorize"),
        Api("torch.utils.benchmark.Fuzzer"),
        Api("torch.utils.benchmark.FuzzedParameter"),
        Api("torch.utils.benchmark.FuzzedTensor"),
        Api("torch.utils.benchmark.CallgrindStats"),
        Api("torch.utils.benchmark.FunctionCounts"),
        Api("torch.get_num_threads"),
        Api("torch.set_num_threads"),
        Api("torch.get_num_interop_threads"),
        Api("torch.set_num_interop_threads"),
        Api("torch.__config__.show"),
        Api("torch.__config__.parallel_info"),
        Api("torch.backends.cpu.get_cpu_capability"),
        Api("torch.backends.mkl.is_available"),
        Api("torch.backends.mkl.verbose"),
        Api("torch.backends.mkldnn.is_available"),
        Api("torch.backends.mkldnn.verbose"),
        Api("torch.backends.mkldnn.flags"),
        Api("torch.backends.openmp.is_available"),
        Api("torch.backends.opt_einsum.is_available"),
        Api("torch.backends.opt_einsum.get_opt_einsum"),
        Api("torch.backends.nnpack.is_available"),
        Api("torch.backends.nnpack.flags"),
        Api("torch.backends.nnpack.set_flags"),
        Api("torch.backends.mha.get_fastpath_enabled"),
        Api("torch.backends.mha.set_fastpath_enabled"),
        Api("torch.backends.kleidiai.is_available"),
        Api("torch.backends.xeon.run_cpu.create_args"),
        Api("torch.backends.python_native.get_dsl_operations"),
        Api("torch.backends.python_native.disable_operations"),
        Api("torch.backends.python_native.enable_operations"),
        Api("torch.backends.python_native.operations_disabled"),
        Api("torch.backends.python_native.disable_dispatch_keys"),
        Api("torch.backends.python_native.enable_dispatch_keys"),
        Api("torch.backends.cuda.is_built"),
        Api("torch.backends.cudnn.is_available"),
        Api("torch.backends.cudnn.version"),
        Api("torch.backends.cusparselt.is_available"),
        Api("torch.backends.cusparselt.version"),
        Api("torch.backends.cusparselt.get_max_alg_id"),
        Api("torch.backends.mps.is_built"),
        Api("torch.backends.mps.is_available"),
        Api("torch.set_float32_matmul_precision"),
        Api("torch.get_float32_matmul_precision"),
        Api("torch.set_flush_denormal"),
        Api("torch.utils.collect_env.get_env_info"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/benchmark_utils.html",
        "https://docs.pytorch.org/docs/2.15/backends.html",
        "https://docs.pytorch.org/docs/2.15/notes/cpu_threading_torchscript_inference.html",
        "https://docs.pytorch.org/docs/2.15/torch_environment_variables.html",
        "https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html",
    ),
)


def _us(seconds: float) -> float:
    return round(seconds * 1e6, 3)


def _measurement_row(name: str, m: Any) -> dict[str, Any]:
    """The fields of a Measurement worth reading, in microseconds."""
    times = sorted(m.times)
    return {
        "name": name,
        # Each stored time is the average over `number_per_run` executions.
        "runs per measurement": m.number_per_run,
        "measurements": len(times),
        "median us": _us(m.median),
        "mean us": _us(m.mean),
        # Interquartile range: the spread of the middle half of the measurements.
        "iqr us": _us(m.iqr),
        "q25 us": _us(times[len(times) // 4]),
        "q75 us": _us(times[min(len(times) - 1, (3 * len(times)) // 4)]),
        "significant figures": m.significant_figures,
        "warnings": m.has_warnings,
    }


@demo("Why a time.perf_counter loop misleads")
def naive_timing(size: int = 256, repeats: int = 20) -> dict[str, Any]:
    """Time a matrix product the naive way and with Timer, and compare what each reports.

    The naive loop mixes three things into one number: one-off costs of the first
    call, however many threads happen to be configured, and the noise of single
    runs. Timer separates them.
    """
    x = torch.randn(size, size)
    laps = []
    for _ in range(repeats):
        start = time.perf_counter()
        x @ x
        laps.append(time.perf_counter() - start)

    # Timer runs the statement once before measuring (warm-up), averages many
    # runs per measurement, and pins the thread count: 1 unless told otherwise,
    # so results from machines with different core counts can be compared.
    one = Timer("x @ x", globals={"x": x}).blocked_autorange(min_run_time=0.05)
    threads = torch.get_num_threads()
    many = Timer("x @ x", globals={"x": x}, num_threads=threads).blocked_autorange(
        min_run_time=0.05
    )
    return {
        "naive: first call us": _us(laps[0]),
        "naive: median of the rest us": _us(statistics.median(laps[1:])),
        "naive: slowest / fastest": round(max(laps) / min(laps), 1),
        "naive loop ran on threads": threads,
        "Timer, 1 thread: median us": _us(one.median),
        f"Timer, {threads} threads: median us": _us(many.median),
        "Timer runs per measurement": one.number_per_run,
        # On an accelerator a naive loop is wrong in a fourth way: calls return
        # before the device finishes. Timer synchronizes CUDA for you.
        "on CUDA": "Timer calls torch.cuda.synchronize(); a naive loop must do it itself",
    }


@demo("Timer: timeit, blocked_autorange, adaptive_autorange")
def timer_methods(size: int = 128, number: int = 200) -> dict[str, Any]:
    """The three ways to run a Timer and the Measurement each returns."""
    timer = Timer(
        stmt="torch.linalg.matrix_norm(x @ y)",
        # setup runs once per measurement and is not timed: build inputs here,
        # so that allocation and random number generation stay out of the result.
        setup="y = x.T.contiguous()",
        # Names the statement can see. Passing only what is needed keeps the
        # benchmark independent of whatever else lives in the calling module.
        globals={"torch": torch, "x": torch.randn(size, size)},
        label="matrix_norm(x @ y)",
        sub_label=f"{size} x {size}",
        num_threads=1,
    )
    # timeit(number): like the standard library's timeit, one measurement that
    # averages exactly `number` runs. Simple, but it gives no idea of the spread.
    fixed = timer.timeit(number)
    # blocked_autorange: picks the number of runs so that one measurement takes
    # long enough for the clock, then repeats measurements until min_run_time
    # has passed. Several measurements give a median and an IQR.
    blocked = timer.blocked_autorange(min_run_time=0.1)
    # adaptive_autorange: keeps measuring until the IQR is below `threshold`
    # times the median (or max_run_time is reached): as long as needed, no longer.
    adaptive = timer.adaptive_autorange(threshold=0.1, min_run_time=0.01, max_run_time=0.5)
    return {
        "rows": [
            _measurement_row(f"timeit({number})", fixed),
            _measurement_row("blocked_autorange", blocked),
            _measurement_row("adaptive_autorange", adaptive),
        ],
        "repr": repr(blocked),
    }


@demo("Compare: a table of measurements")
def compare_table(small: int = 32, large: int = 256, colorize: bool = False) -> dict[str, Any]:
    """Collect measurements of several statements and sizes into one table.

    Compare groups by the metadata given to each Timer: `label` is the table,
    `sub_label` the row, `description` the column and `num_threads` the block.
    """
    results = []
    statements = {"x @ x": "x @ x", "einsum": "torch.einsum('ij,jk->ik', x, x)"}
    for n in (small, large):
        x = torch.randn(n, n)
        for threads in (1, 2):
            for description, stmt in statements.items():
                timer = Timer(
                    stmt,
                    globals={"torch": torch, "x": x},
                    label="matrix product",
                    sub_label=f"n={n}",
                    description=description,
                    num_threads=threads,
                )
                results.append(timer.blocked_autorange(min_run_time=0.02))

    compare = Compare(results)
    # Print only the digits the measurement supports: a noisy timing shown with
    # six digits suggests a precision that is not there.
    compare.trim_significant_figures()
    if colorize:
        # Marks the best and worst entries with ANSI colors (per column by
        # default); meant for a terminal, where print() is what you would call.
        compare.colorize()
    text = str(compare)
    return {
        # The escape codes are removed for display outside a terminal.
        "table": re.sub(r"\x1b\[[0-9;]*m", "", text),
        "contains ANSI color codes": "\x1b[" in text,
        "rows": [
            _measurement_row(f"{m.description}, {m.task_spec.sub_label}, {m.num_threads} thr", m)
            for m in results
        ],
    }


@demo("Fuzzer: benchmark over random shapes")
def fuzzed_benchmark(samples: int = 12, seed: int = 0, max_elements: int = 65536) -> dict[str, Any]:
    """Time an operator on randomly drawn tensor shapes and layouts.

    A benchmark on one hand-picked shape says little about the other shapes. The
    Fuzzer draws sizes, dimension order and step sizes from distributions, so
    slow corners (here: non-contiguous inputs) show up without being planned.
    """
    fuzzer = Fuzzer(
        parameters=[
            # loguniform spreads the samples evenly over orders of magnitude.
            FuzzedParameter("rows", minval=4, maxval=1024, distribution="loguniform"),
            FuzzedParameter("cols", minval=4, maxval=1024, distribution="loguniform"),
        ],
        tensors=[
            FuzzedTensor(
                "x",
                size=("rows", "cols"),
                # Half of the tensors get permuted dimensions or strides, which
                # is what views and transposes produce in real code.
                probability_contiguous=0.5,
                min_elements=64,
                max_elements=max_elements,
            )
        ],
        # A seed makes the "random" benchmark repeatable.
        seed=seed,
    )
    rows = []
    for tensors, tensor_params, params in fuzzer.take(samples):
        x = tensors["x"]
        measured = Timer("x.exp()", globals={"x": x}).blocked_autorange(min_run_time=0.01)
        rows.append(
            {
                "shape": tuple(x.shape),
                "elements": tensor_params["x"]["numel"],
                "contiguous": tensor_params["x"]["is_contiguous"],
                "median us": _us(measured.median),
                "ns per element": round(measured.median * 1e9 / x.numel(), 3),
                "params": f"rows={params['rows']}, cols={params['cols']}",
            }
        )
    return {
        "rows": rows,
        # A dict of {choice: probability} is documented as a third kind of
        # distribution. In torch 2.15.0 its validation is inverted: a dict that
        # sums to 1 is rejected as "not normalized", so only the two named
        # distributions are used here.
        "dict distributions": _dict_distribution_status(),
    }


def _dict_distribution_status() -> str:
    try:
        FuzzedParameter("k", distribution={1: 0.5, 2: 0.5})
    except AssertionError as err:
        return f"rejected in this version: AssertionError: {err}"
    return "accepted"


@demo(
    "Callgrind: count instructions instead of seconds",
    slow=True,
    requires=("valgrind",),
    fast={"run": False},
)
def callgrind_counts(number: int = 10, top: int = 8, run: bool = True) -> dict[str, Any]:
    """Run a statement under valgrind and count the CPU instructions it executes.

    Instruction counts are deterministic to within a fraction of a percent, so
    they detect a 1 % regression that wall-clock noise would hide. They say
    nothing about cache misses or parallel speed.
    """
    timer = Timer("x + 1", setup="x = torch.ones(4)")
    if not run:
        # Starting Python and torch inside valgrind takes most of a minute, so
        # the quick path only describes what the full run returns.
        return {
            "statement": "x + 1",
            "skipped": "pass run=True to start valgrind (about a minute)",
            "returns": "CallgrindStats: counts() and per-function stats()",
        }
    # collect_baseline=False skips a second valgrind run that measures the empty
    # statement; the Python interpreter overhead then stays in the numbers.
    # The result is a CallgrindStats object.
    stats = timer.collect_callgrind(number=number, collect_baseline=False)
    # stats() returns a FunctionCounts table: instructions per C++ function.
    # inclusive=False counts each function without the functions it calls.
    functions = stats.stats(inclusive=False)
    return {
        "statement": "x + 1",
        "type": type(stats).__name__,
        "instructions for all runs": stats.counts(),
        "instructions per run": stats.counts() // number,
        # denoise=True drops counts from the Python interpreter's dictionary
        # lookups, which jitter between runs.
        "instructions per run (denoise=True)": stats.counts(denoise=True) // number,
        "function table type": type(functions).__name__,
        "top functions": [
            # Entries read "file:function [library]"; the library path is dropped.
            {"instructions": count, "function": name.split(" [")[0][:100]}
            for count, name in list(functions)[:top]
        ],
    }


@demo("Thread settings: intra-op and inter-op")
def thread_settings() -> dict[str, Any]:
    """Read the two thread pools and change the one that may be changed."""
    before = torch.get_num_threads()
    try:
        # Intra-op threads split one operator (a large matmul, a convolution)
        # across cores. Lowering the count is the cure for oversubscription when
        # several processes (DataLoader workers, Hogwild) each bring a pool.
        torch.set_num_threads(1)
        during = torch.get_num_threads()
    finally:
        # Process-wide state: put it back so that later demos are not slowed down.
        torch.set_num_threads(before)
    return {
        "os.cpu_count()": os.cpu_count(),
        "torch.get_num_threads()  (intra-op)": before,
        "after torch.set_num_threads(1)": during,
        "restored to": torch.get_num_threads(),
        # Inter-op threads run independent operators side by side (forked tasks
        # of the TorchScript interpreter, torch.futures).
        "torch.get_num_interop_threads()  (inter-op)": torch.get_num_interop_threads(),
        # Not called here on purpose: it can be set only once, before any
        # inter-op work has started, and raises afterwards. Set it at the very
        # top of a program or not at all.
        "torch.set_num_interop_threads(n)": "once per process, before parallel work starts",
        "environment": "OMP_NUM_THREADS / MKL_NUM_THREADS set the default before torch loads",
    }


@demo("Matmul speed against thread count")
def thread_scaling(size: int = 384, max_threads: int = 4, min_run_time: float = 0.05) -> dict:
    """Time one matrix product on 1..max_threads intra-op threads.

    More threads help only while each has enough work and a free core: small
    tensors get slower with threads, and on a machine whose cores are busy with
    other jobs more threads can be slower than one.
    """
    x = torch.randn(size, size)
    before = torch.get_num_threads()
    limit = max(1, min(max_threads, os.cpu_count() or 1))
    rows = []
    try:
        for threads in range(1, limit + 1):
            # Timer(num_threads=...) sets the count for the measurement and
            # restores it afterwards; the finally below is a second safety net.
            timer = Timer("x @ x", globals={"x": x}, num_threads=threads)
            m = timer.blocked_autorange(min_run_time=min_run_time)
            rows.append({"threads": threads, "median us": _us(m.median), "iqr us": _us(m.iqr)})
    finally:
        torch.set_num_threads(before)
    base = rows[0]["median us"]
    for row in rows:
        row["speedup over 1 thread"] = round(base / row["median us"], 2)
    return {"size": size, "rows": rows, "threads after the demo": torch.get_num_threads()}


@demo("torch.__config__: how this build was compiled")
def build_config() -> dict[str, Any]:
    """Parse torch.__config__.show() and parallel_info() into tables.

    These two strings are the first thing to attach to a performance bug report:
    they name the BLAS library, the vector instructions in use and the threading
    runtime, which together explain most CPU speed differences between machines.
    """
    libraries, settings = [], {}
    for line in torch.__config__.show().splitlines():
        line = line.strip().removeprefix("- ")
        if line.startswith("Build settings:"):
            # One long comma-separated list of KEY=VALUE pairs; compiler flag
            # values contain spaces but no ", " followed by an upper-case key.
            for pair in re.split(r", (?=[A-Z_0-9]+=)", line.removeprefix("Build settings: ")):
                key, _, value = pair.partition("=")
                settings[key] = value.strip().rstrip(",")
        elif line and not line.startswith("PyTorch built with"):
            libraries.append(line)

    parallel = {}
    for line in torch.__config__.parallel_info().splitlines():
        key, sep, value = line.strip().partition(" : ")
        if sep:
            parallel[key] = value
        elif line.startswith("ATen parallel backend"):
            parallel["ATen parallel backend"] = line.split(": ", 1)[1]
    short = {
        k: v for k, v in settings.items() if k.startswith(("USE_", "BLAS", "LAPACK", "BUILD_TYPE"))
    }
    return {
        "libraries": libraries,
        "settings": short,
        "compiler": settings.get("CXX_COMPILER", ""),
        "parallel": parallel,
    }


@demo("CPU backends on this machine")
def cpu_backends() -> list[dict[str, Any]]:
    """One row per torch.backends module that matters on CPU: is it there, and what for."""
    b = torch.backends
    dsls = b.python_native.available_dsls
    # Every value is a query; nothing is switched here. What "available" means
    # differs per backend: compiled into this build (mkl, mkldnn, openmp, nnpack,
    # kleidiai) or importable at runtime (opt_einsum, the python_native DSLs).
    return [
        {
            "backend": "cpu.get_cpu_capability()",
            "value": b.cpu.get_cpu_capability(),
            "meaning": "widest vector instruction set the kernels were dispatched to",
        },
        {
            "backend": "mkl.is_available()",
            "value": b.mkl.is_available(),
            "meaning": "Intel oneMKL provides BLAS/LAPACK (matmul, linalg) and FFT",
        },
        {
            "backend": "mkldnn.is_available()",
            "value": b.mkldnn.is_available(),
            "meaning": "oneDNN provides CPU convolution, pooling and bf16 kernels",
        },
        {
            "backend": "mkldnn.enabled",
            "value": b.mkldnn.enabled,
            "meaning": "switch; off falls back to the slower built-in kernels",
        },
        {
            "backend": "openmp.is_available()",
            "value": b.openmp.is_available(),
            "meaning": "OpenMP runs the intra-op thread pool",
        },
        {
            "backend": "opt_einsum.is_available()",
            "value": b.opt_einsum.is_available(),
            "meaning": "the opt_einsum package is installed: einsum can reorder contractions",
        },
        {
            "backend": "opt_einsum.enabled / strategy",
            "value": f"{b.opt_einsum.enabled} / {b.opt_einsum.strategy}",
            "meaning": "use it, and how hard to search (auto, greedy, optimal)",
        },
        {
            "backend": "nnpack.is_available()",
            "value": b.nnpack.is_available(),
            "meaning": "NNPACK convolution kernels, a fallback when oneDNN is absent",
        },
        {
            "backend": "mha.get_fastpath_enabled()",
            "value": b.mha.get_fastpath_enabled(),
            "meaning": "inference fast path of MultiheadAttention / TransformerEncoder",
        },
        {
            "backend": "kleidiai.is_available()",
            "value": b.kleidiai.is_available(),
            "meaning": "Arm KleidiAI kernels (Arm CPUs with SME/SVE only)",
        },
        {
            "backend": "python_native.available_dsls",
            "value": ", ".join(dsls) or "(none)",
            "meaning": "kernel DSLs (Triton, ...) whose native operators can run here",
        },
    ]


@contextlib.contextmanager
def _capture_stdout_fd() -> Iterator[list[str]]:
    """Collect what C libraries write to file descriptor 1 while the block runs.

    oneMKL and oneDNN print their verbose lines from C, past sys.stdout, so
    contextlib.redirect_stdout cannot see them. The descriptor itself is pointed
    at a temporary file and restored afterwards.
    """
    lines: list[str] = []

    def flush_c() -> None:
        # C keeps its own buffer; without flushing it the lines would arrive
        # after the descriptor has been restored.
        with contextlib.suppress(Exception):
            ctypes.CDLL(None).fflush(None)

    sys.stdout.flush()
    flush_c()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "stdout.txt"
        saved = os.dup(1)
        with open(path, "wb") as sink:
            os.dup2(sink.fileno(), 1)
            try:
                yield lines
            finally:
                flush_c()
                os.dup2(saved, 1)
                os.close(saved)
        lines.extend(path.read_text("utf-8", errors="replace").splitlines())


@demo("Backend switches and verbose logs")
def backend_switches(size: int = 64) -> dict[str, Any]:
    """Turn backends off and on with context managers and watch which kernel runs."""
    b = torch.backends
    conv = torch.nn.Conv2d(3, 8, 3)
    image = torch.randn(2, 3, 16, 16)

    def conv_kernel() -> str:
        # The innermost convolution operator in a profile names the backend.
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            conv(image)
        names = [e.name for e in prof.events() if "conv" in e.name]
        return names[-1] if names else "?"

    out: dict[str, Any] = {"conv kernel by default": conv_kernel()}
    with warnings.catch_warnings():
        # Leaving the block re-applies a TF32 flag that only exists for Intel
        # GPUs; on other machines that prints a warning that does not matter here.
        warnings.simplefilter("ignore")
        # flags() is a context manager: the previous values come back on exit,
        # even if the block raises. Useful to prove a bug is in the backend.
        with b.mkldnn.flags(enabled=False):
            out["conv kernel with mkldnn.flags(enabled=False)"] = conv_kernel()
    out["mkldnn.enabled afterwards"] = b.mkldnn.enabled

    # NNPACK has the same pair: flags() for a block, set_flags() for good.
    with b.nnpack.flags(enabled=False):
        pass
    b.nnpack.set_flags(True)

    before = b.mha.get_fastpath_enabled()
    try:
        # The fast path skips autograd bookkeeping in eval mode. Switching it
        # off makes MultiheadAttention take the ordinary path, e.g. to debug a
        # difference between training and inference outputs.
        b.mha.set_fastpath_enabled(False)
        out["mha fast path after set_fastpath_enabled(False)"] = b.mha.get_fastpath_enabled()
    finally:
        b.mha.set_fastpath_enabled(before)
    out["mha fast path restored"] = b.mha.get_fastpath_enabled()

    # The verbose context managers make the library print one line per call:
    # which routine, on how many threads, with which instruction set.
    x = torch.randn(size, size)
    if b.mkl.is_available():
        with _capture_stdout_fd() as mkl_lines, b.mkl.verbose(b.mkl.VERBOSE_ON):
            x @ x
        out["mkl.verbose lines"] = [line[:160] for line in mkl_lines if "SGEMM" in line][:2]
    if b.mkldnn.is_available():
        with _capture_stdout_fd() as dnn_lines, b.mkldnn.verbose(b.mkldnn.VERBOSE_ON):
            conv(image)
        out["mkldnn.verbose lines"] = [line[:160] for line in dnn_lines if ",exec," in line][:3]
    return out


@demo("opt_einsum: the order of contractions")
def einsum_path(n: int = 400, strategy: str = "auto") -> dict[str, Any]:
    """Let einsum choose the cheapest order for a chain of three operands.

    "ij,jk,kl->il" with a narrow last operand: left to right it multiplies two
    n x n matrices first (n**3 work); right to left never builds anything wider
    than n x 2.
    """
    a, b, c = torch.randn(n, n), torch.randn(n, n), torch.randn(n, 2)
    backend = torch.backends.opt_einsum
    saved = (backend.enabled, backend.strategy)
    out: dict[str, Any] = {"opt_einsum available": backend.is_available()}

    def timed() -> tuple[torch.Tensor, float]:
        result = torch.einsum("ij,jk,kl->il", a, b, c)  # warm-up
        m = Timer("torch.einsum('ij,jk,kl->il', a, b, c)", globals=locals() | {"torch": torch})
        return result, _us(m.blocked_autorange(min_run_time=0.03).median)

    try:
        backend.enabled, backend.strategy = True, strategy
        with_path, out["median us, path search on"] = timed()
        # Disabled, einsum contracts strictly from left to right.
        backend.enabled = False
        left_to_right, out["median us, left to right"] = timed()
    finally:
        backend.enabled, backend.strategy = saved
    out["same result"] = bool(torch.allclose(with_path, left_to_right, rtol=1e-3, atol=1e-3))
    package = backend.get_opt_einsum()
    if package is not None:
        # The package can also explain the plan it would choose.
        path, info = package.contract_path("ij,jk,kl->il", a, b, c, optimize=strategy)
        out["contraction path (pairs of operand positions)"] = str(path)
        out["estimated speedup over left to right"] = round(float(info.speedup), 1)
    return out


@demo("python_native: operators written in kernel DSLs")
def python_native_backend() -> dict[str, Any]:
    """Query and switch the operators that PyTorch implements in Python kernel DSLs.

    Some operators (scaled matmul, attention variants) ship as Triton or CuTe DSL
    kernels instead of C++. This backend lists them and lets you fall back to the
    stock implementation, per operator, per DSL or per dispatch key. The DSLs need
    a GPU, so on a CPU machine every one of them reports unavailable.
    """
    native = torch.backends.python_native
    dsls = []
    for name in native.all_dsls:
        controller = getattr(native, name)
        dsls.append(
            {
                "dsl": controller.name,
                "available": controller.available,
                "enabled": controller.enabled,
                "version": str(controller.version),
                "operators": ", ".join(native.get_dsl_operations(name)) or "(none registered)",
            }
        )

    # operations_disabled is the scoped form of disable_operations /
    # enable_operations: the operator is routed back to the stock kernel inside
    # the block. It works whether or not a DSL kernel is registered for it.
    with native.operations_disabled("scaled_mm"):
        inside = native.is_operation_disabled("scaled_mm")
    native.disable_operations("scaled_mm")
    after_disable = native.is_operation_disabled("scaled_mm")
    native.enable_operations("scaled_mm")

    first = getattr(native, native.all_dsls[0])
    # A whole DSL can be switched off the same way, e.g. to rule Triton out
    # while hunting a wrong result.
    with first.disabled():
        dsl_inside = native.is_dsl_disabled(first.name)

    with warnings.catch_warnings():
        # Re-enabling a key registers its kernels again, which the dispatcher
        # reports once as "overriding a previously registered kernel".
        warnings.simplefilter("ignore")
        native.disable_dispatch_keys("CUDA")
        native.enable_dispatch_keys("CUDA")
    return {
        "all_dsls": list(native.all_dsls),
        "available_dsls": list(native.available_dsls),
        "dsls": dsls,
        "inside operations_disabled('scaled_mm')": inside,
        "after disable_operations('scaled_mm')": after_disable,
        "after enable_operations('scaled_mm')": native.is_operation_disabled("scaled_mm"),
        f"inside {first.name}.disabled()": dsl_inside,
        f"{first.name} disabled afterwards": native.is_dsl_disabled(first.name),
    }


@demo("GPU backend flags, read on any machine")
def gpu_backend_flags() -> list[dict[str, Any]]:
    """The switches of the GPU backends and what each one trades.

    Reading a flag needs no GPU, so this table works everywhere; the values only
    take effect where the backend exists. core/41 changes some of them.
    """
    b = torch.backends
    # Read-only on purpose: these are process-wide settings, and the two that
    # matter most for speed (cudnn.benchmark and TF32) also change results.
    return [
        {"flag": "cuda.is_built()", "value": b.cuda.is_built(), "meaning": "compiled with CUDA"},
        {
            "flag": "cuda.matmul.allow_tf32",
            "value": b.cuda.matmul.allow_tf32,
            "meaning": "TensorFloat-32 in matmul: faster on Ampere and newer, ~3 fewer digits",
        },
        {
            "flag": "cuda.matmul.fp32_precision",
            "value": b.cuda.matmul.fp32_precision,
            "meaning": "the newer spelling of the same choice: ieee, tf32 or none (inherit)",
        },
        {
            "flag": "cudnn.is_available() / version()",
            "value": f"{b.cudnn.is_available()} / {b.cudnn.version()}",
            "meaning": "cuDNN provides GPU convolution and RNN kernels",
        },
        {"flag": "cudnn.enabled", "value": b.cudnn.enabled, "meaning": "use cuDNN at all"},
        {
            "flag": "cudnn.benchmark",
            "value": b.cudnn.benchmark,
            "meaning": "time several convolution algorithms per new input shape, keep the fastest",
        },
        {
            "flag": "cudnn.deterministic",
            "value": b.cudnn.deterministic,
            "meaning": "only deterministic convolution algorithms (reproducible, can be slower)",
        },
        {
            "flag": "cudnn.allow_tf32",
            "value": b.cudnn.allow_tf32,
            "meaning": "TensorFloat-32 in cuDNN convolutions",
        },
        {
            "flag": "cusparselt.is_available() / version() / get_max_alg_id()",
            "value": (
                f"{b.cusparselt.is_available()} / {b.cusparselt.version()} / "
                f"{b.cusparselt.get_max_alg_id()}"
            ),
            "meaning": "cuSPARSELt accelerates semi-structured (2:4) sparse matmul",
        },
        {
            "flag": "miopen.immediate",
            "value": b.miopen.immediate,
            "meaning": "AMD ROCm: skip MIOpen's algorithm search (faster start, slower steady state)",
        },
        {
            "flag": "mps.is_built() / is_available()",
            "value": f"{b.mps.is_built()} / {b.mps.is_available()}",
            "meaning": "Apple Metal backend compiled in / usable on this machine",
        },
    ]


@demo("float32 matmul precision and denormal numbers")
def precision_switches() -> dict[str, Any]:
    """Two global switches that trade exactness for speed."""
    matmul = torch.backends.cuda.matmul
    saved = (torch.get_float32_matmul_precision(), matmul.fp32_precision)
    out: dict[str, Any] = {"get_float32_matmul_precision()": saved[0]}
    try:
        for level in ("high", "medium"):
            # "high" and "medium" allow TF32 or bfloat16 arithmetic inside
            # float32 matrix products where a backend has such kernels (CUDA
            # tensor cores). On CPU the setting is accepted and changes nothing.
            torch.set_float32_matmul_precision(level)
            out[f"after set_float32_matmul_precision('{level}')"] = (
                f"cuda.matmul.allow_tf32={matmul.allow_tf32}, "
                f"fp32_precision={matmul.fp32_precision}"
            )
    finally:
        torch.set_float32_matmul_precision(saved[0])
        # Setting the level also writes the backend flag; put that back as well.
        matmul.fp32_precision = saved[1]
    out["restored"] = f"{torch.get_float32_matmul_precision()}, fp32_precision={saved[1]}"

    # Denormals are the tiny numbers below the smallest normal float. CPUs
    # handle them in slow microcode, so code that decays towards zero (filters,
    # recurrent states) can become many times slower. Flushing treats them as 0.
    tiny = torch.tensor([1e-40])  # below float32's smallest normal number, 1.18e-38
    out["1e-40 * 1.0 by default"] = (tiny * 1.0).item()
    supported = torch.set_flush_denormal(True)
    try:
        out["set_flush_denormal(True) supported"] = supported
        out["1e-40 * 1.0 with flushing"] = (tiny * 1.0).item()
    finally:
        torch.set_flush_denormal(False)
    return out


# name, group, what it does. A selection of the variables on the docs pages.
_ENVIRONMENT = (
    ("OMP_NUM_THREADS", "threading", "default number of OpenMP (intra-op) threads"),
    ("MKL_NUM_THREADS", "threading", "threads for oneMKL; wins over OMP_NUM_THREADS"),
    ("CUDA_VISIBLE_DEVICES", "cuda", "which GPUs the process can see, and their order"),
    ("CUDA_LAUNCH_BLOCKING", "cuda", "1 makes CUDA calls synchronous: exact error locations"),
    ("PYTORCH_ALLOC_CONF", "cuda", "allocator options, e.g. max_split_size_mb"),
    ("PYTORCH_CUDA_ALLOC_CONF", "cuda", "older alias of PYTORCH_ALLOC_CONF"),
    ("PYTORCH_NO_CUDA_MEMORY_CACHING", "cuda", "1 disables the caching allocator (debugging)"),
    ("PYTORCH_NVML_BASED_CUDA_CHECK", "cuda", "1 checks for CUDA through NVML: fork-safe"),
    ("CUBLAS_WORKSPACE_CONFIG", "cuda", "cuBLAS workspace; needed for deterministic matmul"),
    ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "cuda", "1 forces TF32 on, whatever the code sets"),
    ("NVIDIA_TF32_OVERRIDE", "cuda", "0 disables TF32 in every NVIDIA library"),
    ("PYTORCH_ENABLE_MPS_FALLBACK", "mps", "1 runs operators MPS lacks on the CPU"),
    ("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "mps", "hard limit of MPS allocations (default 1.7)"),
    ("PYTORCH_MPS_FAST_MATH", "mps", "1 enables fast math in MPS Metal kernels"),
    ("TORCH_LOGS", "debugging", "which components and artifacts log (see core/49)"),
    ("TORCH_SHOW_CPP_STACKTRACES", "debugging", "1 adds the C++ stack to error messages"),
    ("TORCH_CPP_LOG_LEVEL", "debugging", "verbosity of the C++ logger: INFO .. FATAL"),
    ("TORCH_DIST_NAN_CHECK", "debugging", "1 scans torch.distributed send buffers for NaN"),
    ("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "misc", "1 forces torch.load(weights_only=True)"),
    ("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "misc", "1 makes weights_only=False the default"),
    ("TORCH_AUTOGRAD_SHUTDOWN_WAIT_LIMIT", "misc", "seconds to wait for autograd threads at exit"),
    ("TORCH_DEVICE_BACKEND_AUTOLOAD", "misc", "1 imports out-of-tree device backends at start"),
    ("TORCH_HOME", "misc", "where torch.hub caches downloads (see core/48)"),
)


@demo("Environment variables that change torch")
def environment_variables(group: str = "all") -> list[dict[str, Any]]:
    """The variables worth knowing, and whether each is set in this process.

    Most are read once when torch (or the library behind it) starts, so they
    must be set before the process launches, not from Python afterwards.
    """
    rows = []
    for name, kind, meaning in _ENVIRONMENT:
        if group not in ("all", kind):
            continue
        # Only reads the environment; nothing is changed.
        value = os.environ.get(name)
        rows.append(
            {
                "variable": name,
                "group": kind,
                "set here": value is not None,
                "value": value if value is not None else "",
                "what it does": meaning,
            }
        )
    return rows


@demo("xeon.run_cpu: the launcher for Intel Xeon inference")
def xeon_launcher() -> dict[str, Any]:
    """List the options of `python -m torch.backends.xeon.run_cpu`.

    The module is a command-line launcher, not a library: it starts your script
    with thread affinity (numactl/taskset), a faster allocator and one process
    per group of cores. Only its argument parser is built here; nothing is launched.
    """
    # Imported here because torch.backends does not load this submodule itself.
    from torch.backends.xeon import run_cpu

    parser = argparse.ArgumentParser(prog="python -m torch.backends.xeon.run_cpu")
    # create_args adds the launcher's options to a parser that you pass in.
    run_cpu.create_args(parser)
    options = [
        {"option": ", ".join(a.option_strings), "default": str(a.default)}
        for a in parser._actions
        if a.option_strings and a.dest != "help"
    ]
    parsed = parser.parse_args(["--ninstances", "2", "--latency-mode", "infer.py"])
    return {
        "options": options,
        "example": "python -m torch.backends.xeon.run_cpu --ninstances 2 --latency-mode infer.py",
        "parsed ninstances / latency_mode / program": (
            f"{parsed.ninstances} / {parsed.latency_mode} / {parsed.program}"
        ),
    }


@demo("collect_env: the report for bug reports", slow=True)
def environment_report() -> dict[str, Any]:
    """What `python -m torch.utils.collect_env` gathers, as a dict.

    It shells out to pip, the compiler and (where present) nvidia-smi, which is
    why it takes seconds and why issue templates ask for its output verbatim.
    """
    # Same data as the command line tool, before it is formatted as text.
    info = collect_env.get_env_info()
    keep = (
        "torch_version",
        "is_debug_build",
        "cuda_compiled_version",
        "os",
        "gcc_version",
        "clang_version",
        "cmake_version",
        "libc_version",
        "python_version",
        "is_cuda_available",
        "cudnn_version",
        "is_xpu_available",
        "is_xnnpack_available",
    )
    return {name: str(getattr(info, name)) for name in keep}
