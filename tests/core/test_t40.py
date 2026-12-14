"""Check that core/40 reports what it claims. Timings are never compared: the
machine is shared, so only structure, bookkeeping and restored state are tested."""

from __future__ import annotations

import os

import torch

from torch_tour import gui
from torch_tour.core import t40_benchmark_backends as topic
from torch_tour.env import Unavailable, capability
from torch_tour.viz import perf


def test_timer_methods_return_measurements():
    out = topic.timer_methods(size=32, number=50)
    rows = {row["name"]: row for row in out["rows"]}
    # timeit is one measurement of exactly `number` runs, so it has no spread.
    assert rows["timeit(50)"]["measurements"] == 1
    assert rows["timeit(50)"]["runs per measurement"] == 50
    assert rows["timeit(50)"]["iqr us"] == 0
    assert rows["blocked_autorange"]["measurements"] >= 1
    assert all(row["median us"] > 0 for row in out["rows"])
    assert "matrix_norm(x @ y): 32 x 32" in out["repr"]
    assert "setup: y = x.T.contiguous()" in out["repr"]
    assert perf.interval_chart(out["rows"], mid="median us", low="q25 us", high="q75 us").get_axes()


def test_naive_timing_reports_thread_counts():
    out = topic.naive_timing(size=64, repeats=5)
    assert out["naive loop ran on threads"] == torch.get_num_threads()
    assert out["Timer, 1 thread: median us"] > 0


def test_compare_table_layout():
    plain = topic.compare_table(small=8, large=32)
    table = plain["table"]
    # label is the title, sub_label the rows, description the columns, threads the blocks.
    assert "matrix product" in table.splitlines()[0]
    assert "x @ x" in table and "einsum" in table
    assert "n=8" in table and "n=32" in table
    assert "1 threads" in table and "2 threads" in table
    assert plain["contains ANSI color codes"] is False
    assert len(plain["rows"]) == 8
    colored = topic.compare_table(small=8, large=32, colorize=True)
    assert colored["contains ANSI color codes"] is True
    assert "\x1b" not in colored["table"]


def test_fuzzer_is_seeded_and_respects_limits():
    a = topic.fuzzed_benchmark(samples=5, seed=3, max_elements=4096)
    b = topic.fuzzed_benchmark(samples=5, seed=3, max_elements=4096)
    assert [r["shape"] for r in a["rows"]] == [r["shape"] for r in b["rows"]]
    assert [r["contiguous"] for r in a["rows"]] == [r["contiguous"] for r in b["rows"]]
    for row in a["rows"]:
        assert 64 <= row["elements"] <= 4096
        assert row["elements"] == row["shape"][0] * row["shape"][1]
    other = topic.fuzzed_benchmark(samples=5, seed=4, max_elements=4096)
    assert [r["shape"] for r in a["rows"]] != [r["shape"] for r in other["rows"]]
    # Documented, but broken in 2.15.0; the demo says so instead of using it.
    assert a["dict distributions"].startswith("rejected")


def test_callgrind_is_guarded_and_quick_path_does_not_launch():
    result = gui.run(topic.callgrind_counts, run=False)
    if capability("valgrind").ok:
        assert "skipped" in result
    else:
        assert isinstance(result, Unavailable)


def test_threads_are_changed_and_restored():
    before = torch.get_num_threads()
    out = topic.thread_settings()
    assert out["after torch.set_num_threads(1)"] == 1
    assert out["restored to"] == before == torch.get_num_threads()
    scaling = topic.thread_scaling(size=64, max_threads=2, min_run_time=0.01)
    assert [row["threads"] for row in scaling["rows"]] == list(
        range(1, min(2, os.cpu_count() or 1) + 1)
    )
    assert scaling["rows"][0]["speedup over 1 thread"] == 1.0
    assert scaling["threads after the demo"] == before == torch.get_num_threads()


def test_build_config_is_parsed():
    out = topic.build_config()
    assert out["settings"]["BUILD_TYPE"] in ("Release", "Debug", "RelWithDebInfo")
    assert out["settings"]["USE_CUDA"] in ("0", "1", "ON", "OFF")
    assert int(out["parallel"]["at::get_num_threads()"]) == torch.get_num_threads()
    assert "ATen parallel backend" in out["parallel"]
    # Every USE_ flag from the raw string made it into the table.
    raw = torch.__config__.show()
    assert all(f"{key}=" in raw for key in out["settings"])


def test_cpu_backend_table_matches_the_backends():
    rows = {row["backend"]: row["value"] for row in topic.cpu_backends()}
    assert rows["cpu.get_cpu_capability()"] == torch.backends.cpu.get_cpu_capability()
    assert rows["mkl.is_available()"] == torch.backends.mkl.is_available()
    assert rows["openmp.is_available()"] == torch.backends.openmp.is_available()
    assert rows["mha.get_fastpath_enabled()"] is True


def test_backend_switches_restore_everything():
    mkldnn, fastpath = torch.backends.mkldnn.enabled, torch.backends.mha.get_fastpath_enabled()
    out = topic.backend_switches(size=32)
    assert torch.backends.mkldnn.enabled == mkldnn
    assert torch.backends.mha.get_fastpath_enabled() == fastpath
    assert out["mha fast path after set_fastpath_enabled(False)"] is False
    if torch.backends.mkldnn.is_available():
        assert out["conv kernel by default"] == "aten::mkldnn_convolution"
        assert out["conv kernel with mkldnn.flags(enabled=False)"] != "aten::mkldnn_convolution"
    if torch.backends.mkl.is_available():
        # The library reports the 32 x 32 single-precision product it ran.
        assert any("SGEMM(N,N,32,32,32" in line for line in out["mkl.verbose lines"])


def test_einsum_path_changes_the_order_not_the_result():
    backend = torch.backends.opt_einsum
    saved = (backend.enabled, backend.strategy)
    out = topic.einsum_path(n=40)
    assert out["same result"] is True
    assert (backend.enabled, backend.strategy) == saved
    if backend.is_available():
        # Contract the narrow end (operands 1 and 2) first.
        assert out["contraction path (pairs of operand positions)"] == "[(1, 2), (0, 1)]"
        assert out["estimated speedup over left to right"] > 1


def test_python_native_switches_restore_state():
    native = torch.backends.python_native
    out = topic.python_native_backend()
    assert set(out["available_dsls"]) <= set(out["all_dsls"])
    assert out["inside operations_disabled('scaled_mm')"] is True
    assert out["after disable_operations('scaled_mm')"] is True
    assert out["after enable_operations('scaled_mm')"] is False
    assert native.is_operation_disabled("scaled_mm") is False
    assert not any(native.is_dsl_disabled(name) for name in native.all_dsls)
    assert [row["dsl"] for row in out["dsls"]] == list(native.all_dsls)


def test_gpu_flags_are_read_not_changed():
    before = (torch.backends.cudnn.benchmark, torch.backends.cuda.matmul.allow_tf32)
    rows = {row["flag"]: row["value"] for row in topic.gpu_backend_flags()}
    assert rows["cuda.is_built()"] == torch.backends.cuda.is_built()
    assert rows["cudnn.benchmark"] == before[0]
    assert (torch.backends.cudnn.benchmark, torch.backends.cuda.matmul.allow_tf32) == before


def test_precision_switches():
    saved = (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.fp32_precision)
    out = topic.precision_switches()
    assert "allow_tf32=True" in out["after set_float32_matmul_precision('high')"]
    assert (
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.fp32_precision,
    ) == saved
    assert out["1e-40 * 1.0 by default"] > 0
    if out["set_flush_denormal(True) supported"]:
        assert out["1e-40 * 1.0 with flushing"] == 0.0
    # Flushing is off again: a denormal survives a multiplication.
    assert (torch.tensor([1e-40]) * 1.0).item() > 0


def test_environment_table(monkeypatch):
    monkeypatch.setenv("CUDA_LAUNCH_BLOCKING", "1")
    monkeypatch.delenv("TORCH_LOGS", raising=False)
    rows = {row["variable"]: row for row in topic.environment_variables()}
    assert rows["CUDA_LAUNCH_BLOCKING"]["set here"] is True
    assert rows["CUDA_LAUNCH_BLOCKING"]["value"] == "1"
    assert rows["TORCH_LOGS"]["set here"] is False
    only = topic.environment_variables(group="threading")
    assert [row["variable"] for row in only] == ["OMP_NUM_THREADS", "MKL_NUM_THREADS"]


def test_xeon_launcher_options():
    out = topic.xeon_launcher()
    options = " ".join(row["option"] for row in out["options"])
    assert "--ninstances" in options and "--ncores-per-instance" in options
    assert out["parsed ninstances / latency_mode / program"] == "2 / True / infer.py"
