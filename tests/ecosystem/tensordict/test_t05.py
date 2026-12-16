"""Check that tensordict/05 shows what it claims about keyed modules and distributions."""

from __future__ import annotations

import pytest

pytest.importorskip("tensordict")

import tensordict.nn as tdn

from torch_tour.ecosystem.tensordict import t05_nn as topic


def test_sequence_wires_itself_from_keys():
    out = topic.modules_and_keys(batch=2, selected="hidden")
    assert out["seq.in_keys"] == ["obs"]
    assert out["seq.out_keys"] == ["hidden", ("features", "act"), "value"]
    assert out["selected_out_keys=['value']: keys"] == ["obs", "value"]
    assert out["select_subsequence(out_keys=['hidden']): modules"] == 1
    assert out["module(obs=tensor) returns"] == "Tensor"
    assert out["seq(td) returns the same object"]
    nested = topic.modules_and_keys(selected="features.act")
    assert len(nested["select_subsequence(out_keys=['features.act'])"]) == 2


def test_wrappers():
    out = topic.wrappers()
    assert out["WrapModule(reshape(-1)) batch_size"] == [6]
    assert out["TensorDictModuleWrapper keeps keys and parameters"] == (["x"], ["y"], 2)
    assert out["@dispatch called with a tensor"] == [10.0, 10.0]
    assert out["@as_tensordict_module: td['total']"] == [3.0, 3.0]
    assert out["TensorClassModuleBase output"] == ("Outputs", [2.0, 2.0])
    assert out["as_td_module(): type, in_keys, out_keys"][1:] == (["a", "b"], ["total"])


def test_skip_existing():
    out = topic.skipping(precomputed=True)
    assert out["calls with skip_existing on"] == {"encoder": 0, "head": 1}
    assert out["calls with it off (the default)"] == {"encoder": 1, "head": 1}
    assert out["skip_existing() outside"] is False and out["skip_existing() inside"] is True
    assert topic.skipping(precomputed=False)["calls with skip_existing on"]["encoder"] == 1
    assert tdn.skip_existing() is False


def test_interaction_types():
    random = topic.interaction(kind="random", samples=200)
    assert random["action std over the batch"][0] > 0.1
    assert random["log_prob matches the written entry"]
    assert "action_log_prob" in random["keys written"]
    for kind in ("mode", "mean", "deterministic"):
        # One action repeated: the spread is zero up to float rounding.
        assert topic.interaction(kind=kind, samples=50)["action std over the batch"][0] < 1e-6
    assert "median" in topic.interaction(kind="median")["error"]
    assert tdn.interaction_type() is None


def test_distributions():
    out = topic.distributions(samples=4000, low=-0.5, high=1.5)
    lo, hi = out["TruncatedNormal min, max"]
    assert lo >= -0.5 and hi <= 1.5
    assert out["Delta.sample(), log_prob(param), log_prob(other)"][1:] == (
        float("inf"),
        float("-inf"),
    )
    freq, soft = out["OneHotCategorical frequencies"], out["softmax of the logits"]
    assert all(abs(f - s) < 0.03 for f, s in zip(freq, soft, strict=True))
    assert out["mappings at x = [-2, 0, 2]"]["biased_softplus_1.0"][1] == 1.0
    assert out["AddStateIndependentNormalScale: scale, parameters"][1] == [[2]]


@pytest.mark.parametrize("aggregate", [False, True])
def test_composite_log_prob(aggregate):
    out = topic.composite(aggregate=aggregate, batch=3)
    assert out["components"] == ["force", "move"]
    assert out["log_prob type"] == ("Tensor" if aggregate else "TensorDict")
    assert out["sum equals the sum of the parts"]
    assert out["composite_lp_aggregate() inside / outside"] == (aggregate, False)


def test_training_reduces_the_nll():
    records = list(topic.train_gaussian(steps=150, n=128))
    assert len(records) == 150
    assert records[-1].band is not None and records[0].band is None
    first = sum(r.loss for r in records[:10]) / 10
    last = sum(r.loss for r in records[-10:]) / 10
    assert last < first
