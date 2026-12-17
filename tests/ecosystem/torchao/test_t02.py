"""Check that torchao/02 shows what its comments claim about QAT."""

from __future__ import annotations

import pytest

pytest.importorskip("torchao")

import torch

from torch_tour.ecosystem.torchao import t02_qat as topic


def test_fake_quantization_stays_float_and_passes_gradients():
    out = topic.fake_quantization(bits=4, group_size=8)
    facts = out["facts"]
    assert facts["output dtype (still float)"] == "torch.float32"
    # Eight groups of eight values: at most 8 distinct values per group.
    assert facts["distinct values, int grid"] <= 8 * 8
    assert facts["config.group_size"] == 8 and facts["config.is_symmetric"]
    grad = out["gradient"]
    # Straight-through: each gradient is 1 (up to rounding) or 0.
    assert torch.all(((grad - 1).abs() < 1e-6) | (grad == 0))
    assert (grad > 0.5).sum() > (grad == 0).sum()
    assert facts["values with zero gradient (top of the grid)"] == int((grad == 0).sum())
    # The rounding error is bounded by half a step of the coarsest group.
    assert (out["int fake-quantized"] - out["x"]).abs().max() < 0.1


def test_prepare_swaps_modules_and_convert_matches_the_simulation():
    out = topic.prepare_and_convert(bits=4)
    assert {r["class"] for r in out["after prepare"]} == {"FakeQuantizedLinear"}
    assert {r["weight"] for r in out["after prepare"]} == {"Parameter"}
    assert {r["weight"] for r in out["after convert"]} == {"IntxUnpackedToInt8Tensor"}
    facts = out["facts"]
    assert facts["fake quant off equals float"] and facts["on again equals first fake-quant pass"]
    assert facts["SQNR converted vs fake-quant, dB"] > 60
    support = {r["base config"]: r for r in out["base config support"]}
    assert support["IntxWeightOnlyConfig"]["convert"] == "ok"
    assert support["Int8WeightOnlyConfig"]["prepare"].startswith("ValueError")


def test_custom_configs_cover_embeddings_and_learnable_scales():
    facts = topic.custom_configs()["facts"]
    assert facts["model.emb is a FakeQuantizedEmbedding"]
    assert facts["model.fc is a FakeQuantizedLinear"]
    assert "Cannot specify" in facts["convert without a base config"]
    assert facts["scale before initialize_fake_quantizers"] == "None"
    assert facts["scale requires_grad"]
    assert "fc.weight_fake_quantizer.scale" in facts["learnable scales among the parameters"]


def test_qat_beats_ptq_at_two_bits():
    records = list(topic.ptq_versus_qat(bits=2, steps=40))
    final = records[-1].metrics
    assert final["QAT converted accuracy"] > final["PTQ accuracy"] + 0.02
    assert final["QAT converted accuracy"] > final["float fine-tune, then PTQ"]
    assert final["float accuracy"] > final["PTQ accuracy"]
    assert torch.is_grad_enabled()
