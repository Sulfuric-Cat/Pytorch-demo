"""Check that core/22 shows what its comments claim about recurrent layers and embeddings."""

from __future__ import annotations

import pytest

from torch_tour.core import t22_recurrent as topic


@pytest.mark.parametrize("kind", ["RNN", "LSTM", "GRU"])
def test_shapes_follow_the_documented_layout(kind):
    facts = topic.rnn_shapes(kind=kind, num_layers=2, bidirectional=True, batch_first=True)["facts"]
    assert facts["input"] == (3, 5, 4)
    assert facts["output"] == (3, 5, 12)
    assert facts["h_n"] == (4, 3, 6)
    assert facts["h_n[-directions] == output[:, -1, :H] (forward, top layer)"] is True
    assert facts["h_n[-1] == output[:, 0, H:] (backward, top layer)"] is True
    assert facts["h_n[-1] == output[:, -1, H:] (the common mistake)"] is False
    # batch_first moves the batch axis of input and output only.
    time_first = topic.rnn_shapes(kind=kind, batch_first=False)["facts"]
    assert time_first["output"] == (5, 3, 12) and time_first["h_n"] == facts["h_n"]


def test_lstm_projection_shrinks_h_but_not_c():
    out = topic.rnn_shapes(kind="LSTM", num_layers=1, bidirectional=False, proj_size=2)
    assert out["facts"]["h_n"] == (1, 3, 2) and out["facts"]["c_n"] == (1, 3, 6)
    assert out["parameters"]["weight_hr_l0"] == (2, 6)
    # Other layers ignore proj_size instead of failing.
    assert topic.rnn_shapes(kind="GRU", proj_size=2)["facts"]["h_n"][-1] == 6


@pytest.mark.parametrize(("kind", "blocks"), [("RNN", 1), ("LSTM", 4), ("GRU", 3)])
def test_cell_loop_and_equations_match_the_layer(kind, blocks):
    out = topic.cell_unrolled(kind=kind, steps=7, hidden_size=5)
    assert out["cell loop == layer output"] is True
    assert out["hand-written equations == layer output"] is True
    assert out["cell parameter shapes"]["weight_ih"] == (blocks * 5, 3)


def test_hidden_trajectory_shapes_and_bounds():
    gru = topic.hidden_trajectory(kind="GRU", hidden_size=8, steps=30)
    assert gru["hidden state"].shape == (8, 30)
    low, high = gru["hidden range"]
    assert low > -1 and high < 1
    lstm = topic.hidden_trajectory(kind="LSTM", hidden_size=8, steps=30)
    assert lstm["cell state"].shape == (8, 30)
    assert lstm["final cell state matches the layer"] is True


def test_packing_order_and_round_trip():
    out = topic.padding_and_packing(lengths=(2, 5, 3))
    assert out["padded"].shape == (3, 5)
    assert out["batch_sizes"] == [3, 3, 2, 1, 1]
    assert out["sorted_indices"] == [1, 2, 0]
    # Time step by time step, sequences ordered from longest to shortest.
    assert out["data"].tolist() == [10, 20, 0, 11, 21, 1, 12, 22, 13, 14]
    assert out["padded with padding_side='left'"][0].tolist() == [0, 0, 0, 0, 1]
    assert "sorted in decreasing order" in out["enforce_sorted=True on this input"]
    assert out["pad_packed_sequence restores the zero-padded batch"] is True
    assert out["with total_length=max+2"] == (3, 7)
    assert out["unpack_sequence returns the original list"] is True
    assert out["invert_permutation(sorted_indices) == unsorted_indices"] is True
    assert (
        "no error"
        in topic.padding_and_packing(lengths=(5, 3, 2))["enforce_sorted=True on this input"]
    )
    assert topic.padding_and_packing(padding_value=7.0)["padded"][0, -1] == 7.0


@pytest.mark.parametrize("kind", ["RNN", "LSTM", "GRU"])
def test_padding_corrupts_h_n_and_packing_fixes_it(kind):
    out = topic.why_packing_matters(kind=kind)
    padded_error = out["error of h_n per sequence, padded input (lengths 6, 3, 1)"]
    # The longest sequence has no padding and is right; the short ones are not.
    assert padded_error[0] < 1e-6 and min(padded_error[1:]) > 1e-3
    assert max(out["error of h_n per sequence, packed input"]) < 1e-6
    assert out["unpacked output is zero past each length"] is True
    assert out["padded output is zero past each length"] is False
    assert out["padded output gathered at length-1 == each sequence alone"] is True


def test_embedding_lookup_padding_and_gradients():
    out = topic.embedding_layer(padding_idx=0)
    facts = out["facts"]
    assert facts["output == weight[tokens]"] and facts["one_hot(tokens) @ weight == output"]
    assert facts["padding row is zero"] and facts["gradient of the padding row is zero"]
    # Token 2 appears twice, tokens 1 and 4 once; each lookup adds 1 per dimension (3).
    assert facts["gradient row sums (per token id)"] == [0, 3, 6, 0, 3, 0]
    assert facts["weight.grad layout"] == "torch.strided"
    assert facts["from_pretrained: requires_grad (default freeze=True)"] is False
    sparse = topic.embedding_layer(sparse=True, max_norm=1.0)["facts"]
    assert sparse["weight.grad layout"] == "torch.sparse_coo"
    assert max(sparse["row norms after"]) <= 1.0 + 1e-5
    assert max(sparse["row norms before (looked-up rows 1, 2, 4)"]) > 1.0
    assert sparse["rows never looked up keep their norm"] is True


@pytest.mark.parametrize("mode", ["sum", "mean", "max"])
def test_embedding_bag_equals_lookup_plus_reduction(mode):
    out = topic.embedding_bag(mode=mode)
    facts = out["facts"]
    assert out["output"].shape == (3, 3)
    assert facts[f"== Embedding followed by {mode}"] is True
    assert facts["F.embedding_bag == layer"] is True
    assert facts["padding_idx=9: index 9 is ignored"] is True
    if mode == "sum":
        assert facts["per_sample_weights == weighted sum"] is True
    else:
        assert facts[f"per_sample_weights with mode='{mode}'"] == "NotImplementedError"


def test_training_beats_the_baselines():
    result: dict = {}
    records = list(topic.train_forecaster(steps=60, hidden_size=16, result=result))
    assert len(records) == 60 and records[0].step == 1
    assert records[-1].loss < records[0].loss / 3
    assert result["test mse"] < result["mse of 'repeat the last value'"]
    assert result["test mse"] < result["mse of 'predict zero'"]
    assert result["prediction"].shape == result["target"].shape == (40,)


def test_training_logs_to_tensorboard(tmp_path):
    from torch_tour import tb

    writer = tb.make_writer("core/22", run="test", root=tmp_path)
    list(topic.train_forecaster(steps=3, hidden_size=4, writer=writer))
    writer.close()
    assert any((tmp_path / "core-22" / "test").iterdir())
