"""Check that core/37 shows what its comments claim about AOTInductor packages."""

from __future__ import annotations

import os
import sys

import pytest

from torch_tour import gui
from torch_tour.core import t37_aotinductor as topic
from torch_tour.env import Capability, Unavailable, capability

# "inductor" builds a tiny function, so it also catches a compiler that is on
# PATH but cannot build for torch (clang-cl without MSVC on Windows runners).
needs_compiler = pytest.mark.skipif(
    not capability("inductor").ok, reason="needs a working inductor C++ backend"
)


def test_compiling_demos_are_guarded(monkeypatch):
    compiling = [topic.compile_and_load, topic.fresh_process, topic.swap_weights, topic.latency]
    assert all(fn.__demo__.requires == ("inductor",) for fn in compiling)
    # Pretend the compiler is missing: the GUI gets a reason instead of a crash.
    monkeypatch.setattr(
        "torch_tour.gui.missing", lambda *names: Capability("inductor", False, "no compiler")
    )
    assert isinstance(gui.run(topic.compile_and_load), Unavailable)


def test_comparison_table_needs_no_compiler():
    rows = {row["question"]: row for row in topic.where_it_fits()}
    assert "documents no Python API" in rows["torch.nativert"]["AOTInductor"]


@needs_compiler
def test_package_is_a_zip_with_a_shared_library_and_runs_any_declared_batch():
    out = topic.compile_and_load(hidden=8, batch=2)
    assert out["aoti_compile_and_package returned"] == "str ending in 'model.pt2'"
    # torch 2.15's is_pt2_package is wrong on Windows (see core/33).
    assert out["is_pt2_package"] is (sys.platform != "win32")
    assert all(out["output equals eager, per batch size"].values())
    assert out["loaded from the unzipped folder: same output"]
    kinds = {row["what"] for row in out["package entries"]}
    assert "compiled model (shared library)" in kinds
    assert out["get_metadata()"]["AOTI_DEVICE_KEY"] == out["device"].split(":")[0]
    # The 4-element bias of the last layer was inlined into the generated code.
    assert "2.bias" not in out["get_constant_fqns()"]


@needs_compiler
def test_fresh_process_and_runtime_input_checks():
    before = dict(os.environ)
    out = topic.fresh_process(low=1, high=16)
    rows = {row["input"]: row for row in out["runs in the child process"]}
    unchecked, checked = "AOTI_RUNTIME_CHECK_INPUTS=0 (default)", "AOTI_RUNTIME_CHECK_INPUTS=1"
    assert rows["batch 17"][unchecked].startswith("ok (17, 4)")
    assert "expected to be <= 16" in rows["batch 17"][checked]
    assert "expected it to be >= 2" in rows["batch 1"][checked]
    assert rows["batch 3"][checked] == "ok (3, 4), equals eager: True"
    assert out["torch_tour modules the child imported"] == []
    assert dict(os.environ) == before


@needs_compiler
def test_weights_swap_only_when_constants_are_kept():
    kept = topic.swap_weights(keep_constants=True)
    assert kept["load_constants(retrained.state_dict())"] == "loaded"
    assert kept["afterwards the package output"]["equals the retrained model"]
    assert kept["get_constant_fqns()"] == kept["state_dict keys"]
    assert kept["the same dict after the call"]["aot_inductor.package"] is True
    inlined = topic.swap_weights(keep_constants=False)
    assert inlined["load_constants(retrained.state_dict())"] == (
        "RuntimeError: Constant not found: 2.bias"
    )
    assert inlined["afterwards the package output"]["equals the original model"]
