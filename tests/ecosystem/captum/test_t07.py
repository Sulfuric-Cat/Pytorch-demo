"""Check what captum/07 claims about LLM attribution and stochastic gates."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("captum")

from matplotlib import pyplot as plt

from torch_tour.ecosystem.captum import t07_llm_gates as topic
from torch_tour.env import Unavailable


def test_char_tokenizer_round_trips_and_reports_offsets():
    tok = topic.CharTokenizer()
    ids = tok.encode("bob ate")
    assert ids[0] == topic.BOS and tok.decode(torch.tensor(ids)) == "bob ate"
    assert tok.encode("ab", return_tensors="pt").shape == (1, 3)
    assert tok.convert_ids_to_tokens(tok.convert_tokens_to_ids(["a", " "])) == ["a", " "]
    enc = tok("ab", add_special_tokens=False, return_offsets_mapping=True)
    assert enc["offset_mapping"] == [(0, 1), (1, 2)]


def test_the_tiny_model_learns_every_sentence():
    lm = topic.train_char_lm()
    assert lm["correct"] == 16
    assert topic.complete(lm["model"], lm["tokenizer"], "dina went to rome and ate") == " pasta"


def test_the_city_decides_the_answer_not_the_name():
    before = plt.get_fignums()
    out = topic.template_attribution(name="bob", city="tokyo")
    assert out["answer"] == " sushi"
    assert out["seq_attr"]["tokyo"] > 5
    assert abs(out["seq_attr"]["bob"]) < 0.1
    assert out["token_attr"].shape == (len(out["output tokens"]), 2)
    removed = out["prompt with the city removed"]
    assert removed.startswith("bob went to ") and "tokyo" not in removed
    assert (
        removed
        == topic.template_attribution(name="bob", city="tokyo")["prompt with the city removed"]
    )
    assert plt.get_fignums() == before


def test_the_name_gets_no_credit_with_either_baseline_and_one_pass_matches():
    # How much credit the city keeps with the empty baseline depends on the
    # trained model (it varies with the seed and the platform), so only the
    # claims that hold for every trained model are checked.
    realistic = topic.template_attribution(baseline="other names and cities")
    empty = topic.template_attribution(baseline="empty string")
    for out in (realistic, empty):
        assert abs(out["seq_attr"]["bob"]) < 1e-3
    assert realistic["seq_attr"]["tokyo"] > 1.0
    # A GRU has no cache: token-by-token and one-pass forward agree.
    assert empty["one-pass seq_attr (trial 1)"] == pytest.approx(
        list(empty["seq_attr"].values()), abs=1e-4
    )


def test_lime_gives_no_token_attribution():
    pytest.importorskip("sklearn")
    out = topic.template_attribution(method="Lime", num_trials=1)
    assert out["token_attr"] is None and out["token figure"] is None


def test_ablation_gives_the_name_no_credit_but_gradients_do():
    out = topic.token_attribution()
    parts = out["|attribution| by part"]
    assert parts["FeatureAblation"]["name characters"] < 1e-2
    assert parts["LayerIntegratedGradients"]["name characters"] > 0.1
    assert out["is an InterpretableInput"] is True
    assert len(out["input tokens"]) == len("chen went to lima and ate")


def test_pretrained_model_needs_the_download_switch():
    pytest.importorskip("transformers")
    with pytest.raises(Unavailable, match="download=False"):
        topic.pretrained_llm()


@pytest.mark.parametrize("gate_type", ["BinaryConcrete", "Gaussian"])
def test_gates_keep_only_the_informative_features(gate_type):
    records = list(topic.learn_gates(gate_type=gate_type, steps=300))
    final = records[-1].gate_values
    open_gates = set((final > 0.5).nonzero().flatten().tolist())
    assert open_gates == set(topic.INFORMATIVE)
    assert records[-1].mse < records[0].mse


def test_grouped_gates_share_one_value_per_pair():
    records = list(topic.learn_gates(grouped=True, steps=200))
    final = records[-1].gate_values
    assert final.shape == (5,)
    # Features 1, 4 and 7 sit in pairs 0, 2 and 3.
    assert set((final > 0.5).nonzero().flatten().tolist()) == {0, 2, 3}


def test_without_regularisation_useless_gates_stay_open():
    records = list(topic.learn_gates(reg_weight=0.0, steps=100))
    assert (records[-1].gate_values > 0.5).sum() > len(topic.INFORMATIVE)
