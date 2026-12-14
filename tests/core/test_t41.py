"""Check core/41: the queries are right on any machine, and everything that needs
hardware this machine lacks is skipped with a reason instead of crashing."""

from __future__ import annotations

import pytest
import torch

from torch_tour import gui
from torch_tour.core import t41_accelerators as topic
from torch_tour.env import Unavailable, capability, pick_device
from torch_tour.registry import demos
from torch_tour.viz import perf

HAS_ACCELERATOR = torch.accelerator.is_available()


def test_safe_queries_never_raise_and_device_queries_are_explained():
    rows = {row["torch.accelerator."]: row["here"] for row in topic.accelerator_queries()}
    assert rows["is_available()"] == str(HAS_ACCELERATOR)
    assert rows["device_count()"] == str(torch.accelerator.device_count())
    assert rows["current_accelerator()"] == str(torch.accelerator.current_accelerator())
    if HAS_ACCELERATOR:
        assert rows["current_device_index()"].isdigit()
        assert not rows["memory_allocated()"].startswith("RuntimeError")
    else:
        # Without a device these raise; the table shows the error text instead.
        for name in ("current_device_index()", "memory_allocated()", "synchronize()"):
            assert rows[name].startswith("RuntimeError: Cannot access accelerator device")


def test_cpu_module_mirrors_the_device_api():
    out = topic.cpu_module()
    assert out["torch.cpu.is_available()"] is True
    assert out["torch.cpu.device_count()"] == 1
    assert out["torch.cpu.current_device()"] == "cpu"
    assert out["torch.get_device_module('cpu')"] == "torch.cpu"
    assert out["event.query() (always done)"] is True
    assert out["type(torch.cpu.StreamContext(s))"] == "StreamContext"


def test_cpu_capabilities_are_grouped_and_truthful():
    out = topic.cpu_capabilities()
    caps = torch.cpu.get_capabilities()
    assert out["architecture"] == caps["architecture"]
    assert out["type"] == "mappingproxy"
    with pytest.raises(TypeError):
        caps["avx2"] = False  # read-only
    for family in out["families"].values():
        for name, supported in family.items():
            assert bool(caps[name]) is supported
    assert out["families"], "at least one family of this architecture is listed"
    assert perf.capability_grid(out["families"]).get_axes()


def test_streams_and_events_on_this_device():
    out = topic.streams_and_events(size=32)
    if out["device"] == "cpu":
        assert out["stream.query() (all work done)"] is True
        assert out["stream.record_event()"].startswith("RuntimeError")
        assert "device_type=cpu" in out["stream"]
    else:
        assert out["end.query() after end.synchronize()"] is True
        assert out["device milliseconds between the events"] >= 0


def test_pinned_memory_needs_an_accelerator():
    out = topic.pinned_memory(megabytes=1)
    assert out["x.is_pinned()"] is False
    if HAS_ACCELERATOR:
        assert out["x.pin_memory().is_pinned()"] is True
    else:
        assert out["x.pin_memory() without an accelerator"].startswith("RuntimeError")


def test_training_runs_on_the_picked_device():
    steps = list(topic.device_agnostic_training(steps=30))
    assert steps[-1]["loss"] < steps[0]["loss"]
    assert steps[-1]["device"] == str(pick_device())
    if not torch.cuda.is_available():
        # Asking for a device this machine lacks is refused, not attempted.
        with pytest.raises(Unavailable):
            list(topic.device_agnostic_training(steps=1, device="cuda"))


def test_backend_modules_table():
    rows = {row["module"]: row for row in topic.backend_modules()}
    assert rows["torch.cuda"]["is_available()"] == torch.cuda.is_available()
    assert rows["torch.cuda"]["compiled into this build"] == torch.backends.cuda.is_built()
    assert rows["torch.mps"]["is_available()"] == torch.backends.mps.is_available()
    assert rows["torch.xpu"]["device_count()"] == torch.xpu.device_count()
    assert sum(row["is the current accelerator"] for row in rows.values()) <= 1


def test_backend_switches_restore_the_flags():
    cudnn, cuda = torch.backends.cudnn, torch.backends.cuda
    before = (
        cudnn.benchmark,
        cudnn.deterministic,
        cuda.flash_sdp_enabled(),
        cuda.mem_efficient_sdp_enabled(),
        cuda.math_sdp_enabled(),
        cuda.cudnn_sdp_enabled(),
    )
    out = topic.gpu_backend_switches()
    assert out["inside cudnn.flags(benchmark=True)"] == (True, False)
    assert set(out["sdp kernels enabled after enable_*(False)"].values()) == {False}
    after = (
        cudnn.benchmark,
        cudnn.deterministic,
        cuda.flash_sdp_enabled(),
        cuda.mem_efficient_sdp_enabled(),
        cuda.math_sdp_enabled(),
        cuda.cudnn_sdp_enabled(),
    )
    assert after == before


# Demos that need hardware: (function name, capability).
GUARDED = [
    ("device_index_and_stream", "accelerator"),
    ("memory_statistics", "accelerator"),
    ("training_step_memory", "accelerator"),
    ("accelerator_graph", "accelerator"),
    ("cuda_devices", "cuda"),
    ("cuda_memory", "cuda"),
    ("cuda_streams", "cuda"),
    ("cuda_graphs", "cuda"),
    ("cuda_tools", "cuda"),
    ("cuda_memory_history", "cuda"),
    ("mps_backend", "mps"),
    ("xpu_backend", "xpu"),
]


@pytest.mark.parametrize(("name", "needs"), GUARDED)
def test_hardware_demos_skip_with_a_reason(name, needs):
    fn = getattr(topic, name)
    assert needs in fn.__demo__.requires
    result = gui.run(fn)
    if capability(needs).ok:
        assert result is not None and not isinstance(result, Unavailable | type(None))
    else:
        assert isinstance(result, Unavailable)
        assert result.reason


def test_every_demo_is_either_portable_or_guarded():
    guarded = {name for name, _ in GUARDED}
    portable = {fn.__name__ for fn in demos(topic)} - guarded
    assert portable == {
        "accelerator_queries",
        "cpu_module",
        "cpu_capabilities",
        "streams_and_events",
        "pinned_memory",
        "device_agnostic_training",
        "backend_modules",
        "gpu_backend_switches",
    }
