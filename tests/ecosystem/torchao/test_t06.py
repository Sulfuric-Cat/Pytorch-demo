"""Check that torchao/06 shows what its comments claim about the prototypes."""

from __future__ import annotations

import io
from contextlib import redirect_stdout

import pytest

pytest.importorskip("torchao")

import torch
from torch import nn

from torch_tour.ecosystem.torchao import t06_prototype as topic
from torch_tour.env import Unavailable


def test_microscaling_blocks_and_bits():
    small = {r["format"]: r for r in topic.microscaling(rows=64, cols=128)["rows"]}
    # Swizzled scales are padded to whole tiles: more than one per block here.
    assert small["MXFP8 (e4m3 elements)"]["scales"] > 64 * 128 // 32
    rows = {r["format"]: r for r in topic.microscaling(rows=128, cols=256)["rows"]}
    mxfp8 = rows["MXFP8 (e4m3 elements)"]
    assert mxfp8["block_size"] == 32
    assert mxfp8["scales"] == 128 * 256 // 32
    assert "float8_e8m0fnu" in mxfp8["stores"]
    assert mxfp8["bits per weight"] == 8.25
    nvfp4 = rows["NVFP4 weight-only"]
    assert nvfp4["block_size"] == 16 and "per_tensor_scale" in nvfp4["stores"]
    assert rows["MXFP4 (e2m1 elements)"]["bits per weight"] == 4.25
    assert mxfp8["SQNR dB"] > rows["MXFP4 (e2m1 elements)"]["SQNR dB"]


def test_logger_records_and_restores_the_default():
    out = topic.logger_stats(batch=4)
    tags = [r["tag"] for r in out["rows"]]
    assert tags == ["param"] * 4 + ["act"] * 2
    assert out["rows"][4]["extra"] == "MKN=4|16|32"
    assert out["facts"]["files from enable_log_tensor_save_tensors_to_disk"] == [
        "fc1.weight_linear_act.pt",
        "fc2.weight_linear_act.pt",
    ]
    # After the demo the operator prints to stdout again (the documented default).
    sink = io.StringIO()
    with redirect_stdout(sink):
        torch.ops.quant_logger.log_tensor(torch.ones(2), "probe", "", "check")
    assert "fqn='probe'" in sink.getvalue()
    assert isinstance(nn.Linear(2, 2).weight, nn.Parameter)


def test_attention_and_uintx_report_their_requirements():
    out = topic.low_precision_attention()
    assert out["AttentionBackend members"] == ["FP8_FA3"]
    if not out["this machine has a Hopper GPU"]:
        assert "CUDA" in out["apply_low_precision_attention"]
    rows = topic.uintx_configs()["rows"]
    assert all(r["on this machine"].startswith(("runs", "ImportError")) for r in rows)


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the CPU guard")
def test_uintx_gpu_demo_is_guarded():
    with pytest.raises(Unavailable):
        topic.uintx_on_gpu()
