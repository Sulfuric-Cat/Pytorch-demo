"""Capability probes must never crash: a missing feature is a result, not an error."""

from __future__ import annotations

import pytest
import torch

from torch_tour import env


@pytest.mark.parametrize("name", [*env.CHEAP, "multi_gpu", "not_windows", "valgrind"])
def test_probe_reports_without_raising(name):
    cap = env.capability(name)
    assert cap.name == name
    assert cap.ok or cap.reason, "a missing capability must explain itself"


def test_require_raises_unavailable_with_a_reason():
    cap = env.capability("lib:definitely_not_a_real_library")
    assert not cap.ok
    with pytest.raises(env.Unavailable) as err:
        env.require("lib:definitely_not_a_real_library")
    assert "not installed" in err.value.reason


def test_optional_import_of_a_missing_library_fails_on_use_not_on_import():
    placeholder = env.optional_import("definitely_not_a_real_library")
    assert not placeholder
    with pytest.raises(env.Unavailable):
        placeholder.anything  # noqa: B018


def test_optional_import_returns_real_modules():
    assert env.optional_import("math").sqrt(4) == 2


def test_pick_device():
    assert isinstance(env.pick_device(), torch.device)
    assert env.pick_device("cpu").type == "cpu"
    if not torch.cuda.is_available():
        with pytest.raises(env.Unavailable):
            env.pick_device("cuda")


def test_environment_report_is_plain_data():
    report = env.environment_report()
    assert report["torch"] == torch.__version__
    assert "cpu" in report["devices"]
    assert set(report["capabilities"]) == set(env.CHEAP)
