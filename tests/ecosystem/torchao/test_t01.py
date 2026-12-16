"""Check that torchao/01 shows what its comments claim about quantize_."""

from __future__ import annotations

import pytest

pytest.importorskip("torchao")

import torch

from torch_tour.ecosystem.torchao import t01_quantize as topic


def test_gallery_shrinks_8bit_formats_and_explains_the_rest():
    rows = {r["config"]: r for r in topic.config_gallery(repeats=1)}
    base = rows["float32 (no quantization)"]
    for name in ("Int8WeightOnlyConfig", "Float8WeightOnlyConfig"):
        assert rows[name]["status"] == "ok"
        # About 4x smaller: one byte per weight instead of four, plus scales.
        assert rows[name]["size kB"] < base["size kB"] / 3.5
        assert abs(rows[name]["accuracy"] - base["accuracy"]) < 0.02
    # The unpacked int4 layout stores one value per byte: no smaller than int8.
    int4 = rows["IntxWeightOnlyConfig (int4, group 32)"]
    assert int4["fc1.weight stores"].startswith("qdata int8 256×256")
    assert int4["size kB"] >= rows["IntxWeightOnlyConfig (int8, per axis)"]["size kB"]
    assert int4["SQNR dB"] < rows["Int8WeightOnlyConfig"]["SQNR dB"]
    if not torch.cuda.is_available():
        assert rows["Float8DynamicActivationFloat8WeightConfig"]["status"].startswith(
            "unavailable here: AssertionError"
        )
        assert "mslk" in rows["Int4WeightOnlyConfig"]["status"]


@pytest.mark.parametrize("name", topic.INSPECTABLE)
def test_quantized_weight_is_a_torchao_subclass(name):
    out = topic.inside_a_quantized_weight(config_name=name, rows=4, cols=64)
    facts = out["facts"]
    assert facts["isinstance(config, AOBaseConfig)"]
    assert facts["isinstance(weight, TorchAOBaseTensor)"]
    assert facts["weight.dtype, weight.shape"] == "torch.float32, (4, 64)"
    assert "qdata" in out["parts"] and "scale" in out["parts"]
    stored, as_float = (int(v) for v in facts["bytes stored / bytes as float32"].split(" / "))
    assert stored < as_float / 3
    # Only the dynamic-activation config carries an activation recipe.
    assert facts["act_quant_kwargs is a QuantizeTensorKwargs"] == ("Dynamic" in name)


def test_finer_granularity_lowers_the_error():
    out = topic.granularity(bits=4, group_size=16)
    res = out["results"]
    assert res["Int8WeightOnly · PerTensor"]["scales"] == 1
    assert res["Int8WeightOnly · PerRow"]["scales"] == 16
    assert res["Int8WeightOnly · PerGroup(16)"]["scale shape"] == (16, 4)
    assert (
        res["Int8WeightOnly · PerTensor"]["SQNR dB"]
        < res["Int8WeightOnly · PerRow"]["SQNR dB"]
        < res["Int8WeightOnly · PerGroup(16)"]["SQNR dB"]
    )
    assert res["Intx int4 · PerAxis(0)"]["SQNR dB"] < res["Intx int4 · PerGroup(16)"]["SQNR dB"]
    accepted = out["accepted"]
    assert accepted["PerAxis(0)"]["IntxWeightOnly"] == "accepted"
    assert accepted["PerTensor()"]["IntxWeightOnly"] == "rejected"
    assert accepted["PerGroup(16)"]["Int8DynamicActivationInt8Weight"] == "rejected"


def test_fqn_rules_follow_their_precedence():
    out = topic.per_layer_choices()
    kinds = {row["module"]: row for row in out["FqnToConfig result"]}
    assert kinds["enc1"]["weight"] == "Int8Tensor"
    assert kinds["enc2"]["weight"] == "Parameter"
    assert kinds["dec1"]["target dtype"] == "int4"
    assert kinds["dec2"]["weight"] == "Parameter"  # exact parameter name beats the regex
    assert kinds["emb"]["weight"] == "IntxUnpackedToInt8Tensor"
    assert kinds["head"]["activations quantized"] == "yes"
    filtered = {row["module"]: row["weight"] for row in out["filter_fn result"]}
    assert filtered["enc1"] == filtered["enc2"] == "IntxUnpackedToInt8Tensor"
    assert filtered["dec1"] == "Parameter"
    assert out["FqnToConfig with the default filter_fn"].startswith("ValueError")


def test_packing_attempts_report_reasons():
    out = topic.kernels_and_packing()
    assert out["PackingFormat members"][0] == "PLAIN"
    names = [row["KernelPreference"] for row in out["KernelPreference"]]
    assert {"AUTO", "TORCH", "MSLK", "EMULATED"} <= set(names)
    intx = {
        r["Int8DynamicActivationIntxWeightConfig intx_packing_format"]: r
        for r in out["intx packing formats"]
    }
    assert intx["unpacked_to_int8"]["on this machine"].startswith("runs")


def test_trained_classifier_is_cached_but_copies_are_independent():
    a, b = topic.trained_classifier(), topic.trained_classifier()
    with torch.no_grad():
        a.fc1.weight.zero_()
    assert b.fc1.weight.abs().sum() > 0
    x, y = topic.test_set()
    assert topic.accuracy(b, x, y) > 0.7
