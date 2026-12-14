"""Check core/49: the tolerances and checks of assert_close are as stated, make_tensor
options do what they say, torch.monitor windows add up, and every demo restores the
logging configuration and the warn-always flag."""

from __future__ import annotations

import logging

import pytest
import torch
from torch._logging import _internal

from torch_tour.core import t49_testing_logging as topic


def test_default_tolerances_match_the_docs_table():
    rows = {row["dtype"]: (row["rtol"], row["atol"]) for row in topic.default_tolerances()}
    assert rows["float16"] == (1e-3, 1e-5)
    assert rows["bfloat16"] == (1.6e-2, 1e-5)
    assert rows["float32"] == (1.3e-6, 1e-5)
    assert rows["float64"] == (1e-7, 1e-7)
    assert rows["complex64"] == (1.3e-6, 1e-5)
    assert rows["int64"] == (0.0, 0.0) and rows["bool"] == (0.0, 0.0)


def test_tolerance_rule_is_atol_plus_rtol_times_expected():
    out = topic.tolerance_rule(rtol=1e-4, atol=1e-6)
    for pair in out["pairs"]:
        limit = 1e-6 + 1e-4 * abs(pair["expected"])
        # Points far from the boundary must be classified by the documented rule.
        if pair["difference"] < 0.9 * limit:
            assert pair["close"]
        elif pair["difference"] > 1.1 * limit:
            assert not pair["close"]
    assert out["passed"] > 0 and out["failed"] > 0
    assert out["rtol alone"].startswith("ValueError")


def test_checks_fail_by_default_and_pass_when_relaxed():
    rows = {row["case"]: row for row in topic.assert_close_checks()}
    for case in ("dtype", "device", "layout", "NaN", "Python int"):
        row = next(r for name, r in rows.items() if name.startswith(case))
        assert row["default"].startswith("AssertionError"), case
        assert row["result"] == "passes", case
    stride = rows["stride: (1, 2) vs (3, 1)"]
    assert stride["default"] == "passes" and "stride()" in stride["result"]
    subclass = rows["Parameter vs Tensor"]
    assert subclass["default"] == "passes" and subclass["result"].startswith("TypeError")
    assert rows["dict of list vs dict of tuple"]["default"] == "passes"
    assert "shape" in rows["shapes (2, 2) vs (2, 3)"]["default"]


def test_mismatch_message_counts_the_perturbed_elements():
    out = topic.mismatch_message(wrong=4, size=50, error=1e-2)
    assert "Mismatched elements: 4 / 50 (8.0%)" in out["assert_close message"]
    assert out["torch.allclose(actual, expected)"] is False
    assert out["with msg=callable"].startswith("AssertionError: seed 0, size 50")
    assert topic.mismatch_message(wrong=3, error=1e-7)["assert_close message"] == "passes"


@pytest.mark.parametrize("dtype", ["float32", "int8", "uint8", "bool", "complex64"])
def test_make_tensor_options(dtype):
    out = topic.make_tensor_options(dtype=dtype)
    assert out["noncontiguous: is_contiguous()"] is False
    assert out["memory_format=channels_last: stride()"] == (48, 1, 12, 3)
    assert out["exclude_zero: zeros left"] == 0
    assert out["noncontiguous and memory_format together"].startswith("ValueError")
    if dtype in ("int8", "uint8", "bool"):
        assert out["requires_grad=True"].startswith("ValueError")
    else:
        assert out["requires_grad=True: is a leaf"] is True
    # Documented default ranges: [-9, 9] for signed and float, [0, 10) for unsigned.
    if dtype == "float32":
        assert out["min"] >= -9 and out["max"] <= 9
    if dtype == "uint8":
        assert out["min"] >= 0 and out["max"] <= 9


def test_make_tensor_clamps_to_the_dtype():
    out = topic.make_tensor_options(dtype="int8", low=-1000, high=1000)
    assert out["min"] >= -128 and out["max"] <= 127


def test_monitor_events_round_trip():
    out = topic.monitor_events(epochs=2)
    assert [e["epoch"] for e in out["events received"]] == [0, 1]
    assert out["received after unregister"] == 0
    # A bool value comes back as a float.
    assert out["data types after the round trip"]["best"] == "float"
    assert out["data types after the round trip"]["epoch"] == "int"


def test_stat_windows_account_for_every_value():
    out = topic.monitor_stat_windows(window_ms=20, samples=30, interval_ms=1.0)
    windows = out["windows"]
    assert sum(w["count"] for w in windows) == 30
    for w in windows:
        assert w["min"] <= w["mean"] <= w["max"]
        assert w["sum"] == pytest.approx(w["mean"] * w["count"])
    # VALUE was requested but is not reported.
    assert not any(key.endswith(".value") for key in out["keys in each event"])
    assert out["event name"] == "torch.monitor.Stat"


def test_max_samples_logs_early_and_drops_the_rest():
    out = topic.monitor_max_samples(max_samples=3, adds=6)
    assert [t["count"] for t in out["trace"]] == [1, 2, 0, 0, 0, 0]
    assert out["logged"] == [{"capped.count": 3.0, "capped.sum": 3.0}]


def test_tensorboard_handler_writes_only_stats(tmp_path):
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(log_dir=str(tmp_path))
    try:
        out = topic.monitor_tensorboard(writer=writer, samples=10)
    finally:
        writer.close()
    assert out["tags"] == ["step_time_ms.max", "step_time_ms.mean"]
    assert out["steps used"] == [0]


def _logging_state():
    return (
        dict(_internal.log_state.log_qname_to_level),
        set(_internal.log_state.artifact_names),
        logging.getLogger("torch._dynamo").getEffectiveLevel(),
        len(logging.getLogger("torch._dynamo").handlers),
    )


@pytest.fixture
def no_torch_logs_env(monkeypatch):
    monkeypatch.delenv("TORCH_LOGS", raising=False)


def test_compile_logs_are_captured_and_settings_restored(no_torch_logs_env):
    before = _logging_state()
    out = topic.capture_compile_logs(dynamo_level="ERROR", artifacts=("recompiles",))
    # With dynamo at ERROR only the artifact speaks: one record per recompile.
    assert out["per source"] == {"artifact: recompiles": 2}
    assert out["equivalent TORCH_LOGS"] == "-dynamo,recompiles"
    assert _logging_state() == before


def test_previous_custom_settings_survive(no_torch_logs_env):
    torch._logging.set_logs(dynamo=logging.INFO, graph_breaks=True)
    try:
        before = _logging_state()
        topic.torch_logs_syntax(setting="+all")
        assert _logging_state() == before
    finally:
        torch._logging.set_logs()


def test_torch_logs_translation_matches_torch(no_torch_logs_env):
    for setting in ("+dynamo,aot,guards", "-dynamo,+inductor", "dynamo,recompiles"):
        ours = topic._torch_logs_to_settings(setting)
        theirs = _internal._parse_log_settings(setting)
        assert {k for k, v in ours.items() if v is True} == theirs.artifact_names
        out = topic.torch_logs_syntax(setting=setting)
        levels = out["effective levels while set"]
        for component in ("dynamo", "aot", "inductor"):
            if component in ours:
                assert levels[component] == logging.getLevelName(ours[component])


def test_torch_logs_env_makes_logging_demos_unavailable(monkeypatch):
    from torch_tour.env import Unavailable

    monkeypatch.setenv("TORCH_LOGS", "dynamo")
    with pytest.raises(Unavailable):
        topic.torch_logs_syntax()


def test_warn_always_is_restored():
    before = torch.is_warn_always_enabled()
    out = topic.warn_always(calls=4)
    assert out["warnings with warn_always on"] == 4
    assert out["warnings with warn_always off"] <= 1
    assert out["is_warn_always_enabled() while on"] is True
    assert torch.is_warn_always_enabled() == before
