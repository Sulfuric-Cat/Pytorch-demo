"""Check core/50: the compiled function matches the Python loop, the operator is
registered and loadable from a new process, the setup.py objects are plain setuptools
extensions, and a missing ninja is reported as Unavailable. Each build is run once per
test session; a build takes tens of seconds."""

from __future__ import annotations

import os

import pytest
import torch.utils.cpp_extension as cpp

from torch_tour.core import t50_cpp_extension as topic
from torch_tour.env import Unavailable, missing

needs_build = pytest.mark.skipif(
    missing("compiler") is not None or not cpp.is_ninja_available(),
    reason="needs a C++ compiler and ninja",
)


@pytest.fixture(scope="module")
def inline():
    return topic.inline_extension(n=500, decay=0.75)


@pytest.fixture(scope="module")
def operator():
    return topic.custom_operator(decay=0.5, check_in_new_process=True)


def test_python_reference():
    assert topic._decayed_sum_python([1.0, 2.0, 3.0], 0.5) == [1.0, 2.5, 4.25]


def test_unique_names_do_not_collide():
    assert topic._unique("x") != topic._unique("x")
    assert topic._unique("tour").isidentifier()


def test_toolchain_report():
    out = topic.toolchain()
    assert out["include_paths()"] == cpp.include_paths()
    assert out["library_paths()"] == cpp.library_paths()
    assert out["is_ninja_available()"] == cpp.is_ninja_available()
    assert (out["verify_ninja_availability()"] == "found") == cpp.is_ninja_available()


@needs_build
def test_inline_extension_matches_python(inline):
    assert inline["equal to the Python loop"] is True
    assert inline["module name"].startswith("tour_inline_")
    assert "build.ninja" in inline["files in the build folder"]
    assert any(f.endswith((".so", ".pyd")) for f in inline["files in the build folder"])
    assert inline["float32 input"] == "RuntimeError: decayed_sum expects float64"
    assert inline["docstring"] == "y[i] = decay * y[i-1] + x[i], in C++"


@needs_build
def test_operator_is_registered_and_loadable_elsewhere(operator):
    name = next(k for k in operator if k.startswith("torch.ops."))
    assert operator[name] == operator["Python reference"] == [1.0, 2.5, 4.25, 6.125]
    assert operator["schema"].endswith("::decayed_sum(Tensor x, float decay) -> Tensor")
    assert operator["new process, torch.ops.load_library"] == "[1.0, 2.5, 4.25, 6.125]"
    assert operator["on the meta device"].startswith("NotImplementedError")


def test_setup_py_objects():
    out = topic.setup_py_route()
    assert out["CppExtension type"] == "setuptools.extension.Extension"
    assert out["language"] == "c++"
    assert "torch_cpu" in out["libraries"] and "c10" in out["libraries"]
    assert out["include_dirs"] == cpp.include_paths()
    assert out["BuildExtension is a"] == "build_ext"
    if not os.environ.get("CUDA_HOME") and not cpp.CUDA_HOME:
        assert out["CUDAExtension"].startswith("OSError")


def test_missing_ninja_is_unavailable(monkeypatch):
    monkeypatch.setattr(topic, "is_ninja_available", lambda: False)
    with pytest.raises(Unavailable, match="ninja"):
        topic.inline_extension(n=10)
    with pytest.raises(Unavailable, match="ninja"):
        topic.custom_operator(check_in_new_process=False)


def test_platform_table_marks_this_machine():
    rows = topic.platform_requirements()
    assert sum(row["this machine"] == "yes" for row in rows) == 1
