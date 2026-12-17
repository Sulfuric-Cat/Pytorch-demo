"""Check that torchao/03 shows what its comments claim about sparsity."""

from __future__ import annotations

import pytest

pytest.importorskip("torchao")

import torch

from torch_tour.ecosystem.torchao import t03_sparsity as topic
from torch_tour.env import Unavailable


def test_two_to_four_keeps_the_two_largest_of_four():
    facts = topic.two_to_four(rows=4, cols=16)["facts"]
    assert facts["zeros per group of 4 (all groups)"] == [2]
    assert facts["kept the two largest of each four"]
    assert facts["fraction zero"] == 0.5
    assert facts["weight type after apply_fake_sparsity"] == "Parameter"
    if not torch.cuda.is_available():
        assert "Only CUDA" in facts["sparsify_(model, semi_sparse_weight()) here"]


def test_wanda_keeps_loud_channels_and_lowers_the_error():
    out = topic.wanda_versus_magnitude(loud_channels=4, loudness=8.0)
    facts = out["facts"]
    assert facts["module type after prepare"] == "ParametrizedLinear"
    assert facts["module type after squash_mask"] == "Linear"
    assert facts["zeros after squash_mask"] == 0.5
    assert facts["kept weights on loud channels, Wanda"] > 0.9
    assert facts["relative output error, Wanda"] < facts["relative output error, magnitude"]
    norms = out["channel norms"]
    assert norms[:4].min() > norms[4:].max()


def test_accuracy_falls_with_sparsity():
    out = topic.accuracy_vs_sparsity(levels=(0.0, 0.9))
    for curve in out["curves"].values():
        assert curve[0] > curve[1]
    assert out["curves"]["magnitude"][0] == out["curves"]["Wanda"][0]
    assert set(out["2:4"]) == {"2:4 by magnitude (apply_fake_sparsity)", "2:4 by Wanda"}


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the CPU guard")
def test_sparse_kernels_are_guarded_on_cpu():
    with pytest.raises(Unavailable):
        topic.semi_structured_speed()
