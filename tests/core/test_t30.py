"""Check that core/30 shows what its comments claim about autocast and gradient scaling."""

from __future__ import annotations

import pytest
import torch

from torch_tour.core import t30_amp as topic
from torch_tour.env import Unavailable


def test_autocast_queries():
    out = topic.autocast_state()
    # "Available" is about the device type, not about this machine's hardware.
    assert out["is_autocast_available('cuda')"] is True
    assert out["is_autocast_available('meta')"] is False
    assert out["get_autocast_dtype('cpu') outside"] == "bfloat16"
    assert out["get_autocast_dtype('cuda') outside"] == "float16"
    assert out["is_autocast_enabled('cpu') outside"] is False
    assert out["is_autocast_enabled('cpu') inside"] is True
    assert out["is_autocast_enabled() inside a CPU region"] is False
    assert out["nested enabled=False: is_autocast_enabled('cpu')"] is False
    assert out["back in the outer region"] is True
    assert out["is_autocast_enabled('cpu') in a new thread"] is False
    assert out["dtype=float64 requested: enabled"] is False
    assert "not supported" in out["warning"]
    assert not torch.is_autocast_enabled("cpu")


def test_manual_enter_and_exit_restore_the_state():
    out = topic.under_the_hood()
    assert [s["mm output dtype"] for s in out["steps"]] == ["bfloat16", "float32"]
    assert [s["nesting depth"] for s in out["steps"]] == [1, 0]
    assert out["state restored"] is True
    assert torch.get_autocast_dtype("cpu") == torch.bfloat16


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_measured_op_lists_match_the_cpu_reference(dtype):
    out = topic.op_gallery(device="cpu", dtype=dtype)
    rows = {r["op"]: r for r in out["rows"]}
    assert all(r["agrees"] for r in out["rows"]), [r["op"] for r in out["rows"] if not r["agrees"]]
    assert rows["mm"]["float32 in"] == dtype
    assert rows["cross_entropy"][f"{dtype} in"] == "float32"
    # softmax is on the CUDA float32 list but not on the CPU one.
    assert rows["softmax"][f"{dtype} in"] == dtype
    assert rows["index_copy"]["measured"] == "promotes to the widest input"
    assert rows["index_copy"]["mixed in, autocast off"].startswith("error")
    assert rows["dot"][f"mixed in ({dtype} + float32)"].startswith("error")


def test_op_reference_lists():
    cpu = topic.OP_REFERENCE["cpu"]
    assert {"mm", "conv2d", "scaled_dot_product_attention"} <= set(cpu["bfloat16"])
    assert {"cross_entropy_loss", "mse_loss", "inverse"} <= set(cpu["float32"])
    assert cpu["promote"] == ("cat", "stack", "index_copy")
    assert {"softmax", "layer_norm"} <= set(topic.OP_REFERENCE["cuda"]["float32"])
    out = topic.op_reference("cuda")
    assert "softmax" in out["in the CUDA float32 list but not in the CPU one"]
    assert "cross_entropy" not in out["in the CUDA float32 list but not in the CPU one"].split(", ")


def test_trace_keeps_parameters_float32_and_halves_low_precision_activations():
    out = topic.trace_model(batch=4)
    dtypes = {r["layer"]: r["output dtype"] for r in out["rows"]}
    assert dtypes["conv"] == dtypes["relu"] == dtypes["fc1"] == dtypes["fc2"] == "bfloat16"
    assert dtypes["layer_norm"] == dtypes["gelu"] == "float32"
    assert out["loss dtype"] == "float32"
    assert out["parameter dtypes"] == out["gradient dtypes"] == ["float32"]
    for row in out["rows"]:
        expected = row["bytes in float32"] // (2 if row["output dtype"] == "bfloat16" else 1)
        assert row["output bytes"] == expected


def test_nesting_needs_a_manual_cast():
    out = topic.nesting()
    assert out["e = mm(a, b) in the region"] == "bfloat16"
    assert out["mm(c, e) with autocast off"].startswith("error")
    assert out["mm(c, e.float()) with autocast off"] == "float32"
    assert out["mm(d, f) back in the region"] == "bfloat16"
    assert out["@torch.autocast decorated function returns"] == "bfloat16"
    assert out["after it returned, autocast is"] == "off"


@pytest.mark.parametrize("calls", [1, 4])
def test_weight_cache_converts_parameters_once(calls):
    out = topic.weight_cache(calls=calls)
    assert out["weight and bias conversions, cache_enabled=True"] == 2
    assert out["weight and bias conversions, cache_enabled=False"] == 2 * calls


def test_custom_fwd_and_bwd():
    out = topic.custom_function()
    cast = out["cast_inputs=float32"]
    assert cast["forward: input dtypes"] == ("float32", "float32")
    assert cast["forward: autocast enabled"] is False
    assert cast["backward: autocast enabled"] is False
    assert cast["output dtype"] == "float32"
    follow = out["no cast_inputs"]
    assert follow["forward: input dtypes"] == ("bfloat16", "float32")
    assert follow["forward: autocast enabled"] is True
    # Backward runs after the region ended; custom_bwd brings the state back.
    assert follow["backward: autocast enabled"] is True
    assert follow["output dtype"] == "bfloat16"
    assert out["outside a region, cast_inputs=float32: output dtype"] == "bfloat16"
    assert out["gradient dtypes follow the inputs"] == ("bfloat16", "float32")


def test_float16_range_and_scaling():
    out = topic.float16_range(scale_power=16)
    assert out["float16: max"] == 65504.0
    assert out["float16: smallest subnormal (2**-24)"] == 2.0**-24
    assert out["1e-8 in float16"] == 0.0
    assert out["1e-8 * 2**16 in float16, divided back"] == pytest.approx(1e-8, rel=1e-3)
    assert out["largest magnitude that survives the scaling"] == pytest.approx(65504 / 65536)
    errors = out["relative error"]
    x = torch.tensor(out["log10 magnitude"])
    tiny = (x < -8).nonzero().flatten().tolist()
    assert all(errors["float16"][i] == 1.0 for i in tiny)
    assert all(errors["bfloat16"][i] < 0.01 for i in tiny)


def test_scaling_rescues_underflowing_gradients():
    rows = topic.underflow_in_backward()["rows"]
    assert all(r["zero in float32"] == 0.0 for r in rows)
    assert all(r["zero with float16 autocast"] == 1.0 for r in rows)
    assert all(r["zero with float16 and scale 2**16"] == 0.0 for r in rows)
    # With a large loss nothing underflows in the first place.
    big = topic.underflow_in_backward(loss_factor=1.0)["rows"]
    assert all(r["zero with float16 autocast"] == 0.0 for r in big)


def test_grad_scaler_skips_overflow_and_adapts_the_scale():
    out = topic.scaler_steps(init_scale=1024.0, growth_interval=3, inf_at=4, steps=10)
    rows = {r["step"]: r for r in out["rows"]}
    assert [s for s, r in rows.items() if r["optimizer step skipped"]] == [4]
    assert rows[1]["scaled grad[0]"] == 1024.0 and rows[1]["unscaled grad[0]"] == 1.0
    assert rows[3]["scale after update"] == 2048.0  # three clean steps: doubled
    assert rows[4]["scale after update"] == 1024.0  # overflow: halved
    assert rows[4]["grad norm"] == float("inf")
    assert out["state_dict"]["scale"] == rows[10]["scale after update"]
    assert out["restored scale"] == out["state_dict"]["scale"]
    assert out["restored growth_interval"] == 3
    assert out["disabled scaler: scale(loss) is loss"] is True


def test_scaler_training_loop_runs_with_cpu_float16():
    # The accelerator demo's loop, on the CPU (whose autocast accepts float16).
    records = list(topic.scaler_training_run(torch.device("cpu"), steps=8, width=16))
    assert len(records) == 8 and not any(r.skipped for r in records)
    assert records[0].scale == 65536.0
    assert records[0].loss_autocast == pytest.approx(records[0].loss_float32, rel=1e-2)


@pytest.mark.skipif(torch.accelerator.is_available(), reason="checks the CPU-only guard")
def test_gradscaler_demo_needs_an_accelerator():
    with pytest.raises(Unavailable):
        next(topic.gradscaler_training(steps=2))


def test_autocast_training_tracks_float32(tmp_path):
    from torch_tour import tb
    from torch_tour.core.t28_training_loop import read_tags

    writer = tb.make_writer("core/30", run="amp", root=tmp_path)
    records = list(topic.autocast_training(steps=40, writer=writer))
    writer.close()
    first, last = records[0], records[-1]
    assert first.loss_autocast == pytest.approx(first.loss_float32, rel=2e-2)
    assert last.loss_float32 < first.loss_float32 and last.loss_autocast < first.loss_autocast
    assert last.weight_gap > 0
    tags = read_tags(tmp_path / "core-30" / "amp")
    assert "weight_gap" in tags["scalars"]


def test_training_demo_leaves_the_thread_count_alone():
    threads = torch.get_num_threads()
    steps = topic.autocast_training(steps=3)
    next(steps)
    assert torch.get_num_threads() == threads
    steps.close()


def test_float32_and_autocast_outputs_are_close():
    out = topic.float32_vs_autocast(batch=8, width=64, repeats=1)
    assert out["outputs close (rtol 5e-2, atol 5e-2)"] is True
    assert out["activation bytes, autocast"] * 2 == out["activation bytes, float32"]
    assert out["activation bytes per layer, autocast / float32"] == [0.5] * 5
