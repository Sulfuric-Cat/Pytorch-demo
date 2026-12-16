"""Check that torchrec/02 shows what its comments claim about embedding modules."""

from __future__ import annotations

import pytest

pytest.importorskip("torchrec")

from torch_tour.ecosystem.torchrec import t02_embeddings as topic


@pytest.mark.parametrize("pooling", ["SUM", "MEAN"])
@pytest.mark.parametrize("share", [True, False])
def test_ebc_matches_embedding_bag(pooling, share):
    out = topic.embedding_bag_collection(pooling=pooling, share_item_table=share, dim=3)
    facts = out["facts"]
    assert all(facts[f"== F.embedding_bag(mode='{pooling.lower()}') per feature"].values())
    assert facts["output shape (batch, sum of dims)"] == (3, 9)
    assert out["keys"] == ["user", "item", "history"]
    assert facts["history of sample 1 (empty bag)"] == [0.0, 0.0, 0.0]
    # Sharing saves one 10 x 3 table.
    assert facts["parameters"] == (2 if share else 3) * 30
    assert facts["init within +-sqrt(1/rows) = 0.316"] is True
    assert facts["reset_parameters() draws new rows"] is True


def test_embedding_collection_keeps_every_id():
    facts = topic.embedding_collection(dim=2)["facts"]
    assert facts["history: values() shape (ids, dim)"] == (5, 2)
    assert facts["history: lengths()"] == [3, 0, 2]
    assert facts["values == weight[ids]"] is True
    assert facts["history: weights() (= the ids, need_indices)"] == [4, 9, 8, 7, 2]
    assert facts["embedding_names_by_table()"] == [["item", "history"]]
    assert facts["EmbeddingConfig has a pooling field"] is False


def test_weighted_and_position_weighted_pooling():
    facts = topic.weighted_features(decay=0.5)["facts"]
    assert facts["EBC(is_weighted=True) == F.embedding_bag(per_sample_weights)"] is True
    assert facts["weights the processor attached"] == [1.0, 0.5, 0.25, 1.0, 0.5]
    assert facts["sample 0 == E[4] + d*E[9] + d^2*E[8]"] is True
    assert facts["empty bag pools to zeros"] is True
    assert facts["position weights get gradients"] is True
    # No bag has a 4th id, so the last position weight gets no gradient.
    assert facts["gradient per position"][3] == 0.0


@pytest.mark.parametrize("policy", ["LFU", "LRU", "DistanceLFU"])
def test_managed_collisions_keep_the_fallback_row_free(policy):
    out = topic.managed_collisions(policy=policy, slots=6, batches=8, seed=1)
    assert len(out["table"]) == 8 and len(out["table"][0]) == 6
    assert all(row[-1] == -1 for row in out["table"])
    # Raw ids that own a row map to that row; all others go to the fallback.
    owners = {raw: r for r, raw in enumerate(out["table"][-1]) if raw >= 0}
    last = out["last batch"]
    for raw, row in zip(last["raw ids"], last["rows"], strict=True):
        assert row == owners.get(raw, 5)
    assert out["hit rate"][0] == 0.0
    assert 0 < out["best fixed table"] < 1


def test_lfu_keeps_the_most_frequent_ids():
    out = topic.managed_collisions(policy="LFU", slots=8, batches=40, seed=0)
    assert out["facts"]["mean hit rate after the first batch"] > 0.3
    assert out["table"][-1] == out["table"][-2]


def test_interaction_modules_match_their_formulas():
    out = topic.interaction_modules(in_features=8, num_layers=2, low_rank=2)
    facts = out["facts"]
    assert facts["CrossNet == x0 * (W x_l + b) + x_l, by hand"] is True
    assert facts["FM == sum of all pairwise products of the flattened input"] is True
    assert facts["FM == textbook sum of <e_i, e_j> over features"] is False
    assert facts["DeepFM == dense_module(flattened embeddings)"] is True
    assert facts["SwishLayerNorm == x * sigmoid(LayerNorm(x))"] is True
    params = out["parameters"]
    assert params["CrossNet"] == 2 * (8 * 8 + 8)
    assert params["LowRankCrossNet"] == 2 * (2 * 8 * 2 + 8)
    assert params["VectorCrossNet"] == 2 * (8 + 8)
    assert set(facts["output shapes"].values()) == {(5, 8)}
