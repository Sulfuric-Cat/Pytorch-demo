"""Check what captum/06 claims about TCAV and influential examples."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("captum")

from torch.utils.data import DataLoader, TensorDataset

from torch_tour.ecosystem.captum import t06_concept_influence as topic


def test_torch_classifier_learns_two_separable_concepts():
    g = torch.Generator().manual_seed(0)
    x = torch.cat([torch.randn(40, 5, generator=g) + 3, torch.randn(40, 5, generator=g) - 3])
    y = torch.cat([torch.full((40,), 7), torch.full((40,), 9)])
    clf = topic.TorchLinearClassifier()
    stats = clf.train_and_eval(DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True))
    assert float(stats["accs"]) == 1.0
    assert clf.classes() == [7, 9]
    assert clf.weights().shape == (2, 5)


def test_tcav_finds_the_horizontal_concept_at_conv2():
    out = topic.tcav_scores(n_random=2)
    score = {(r["class"], r["concept"], r["layer"]): r for r in out["rows"]}
    assert score[("horizontal bar", "horizontal", "conv2")]["TCAV score (mean)"] > 0.9
    assert score[("vertical bar", "horizontal", "conv2")]["TCAV score (mean)"] < 0.1
    assert score[("vertical bar", "vertical", "conv2")]["TCAV score (mean)"] > 0.9
    # Stable against every random set, not only on average.
    assert min(score[("horizontal bar", "horizontal", "conv2")]["against each random set"]) > 0.9
    assert out["TCAV is a ConceptInterpreter"] is True
    assert all(a["CAV classifier accuracy"] > 0.7 for a in out["cav accuracy"])


def test_self_influence_ranks_the_flipped_labels_first():
    out = topic.self_influence(n_flipped=6)
    for row in out["rows"]:
        assert row["mislabeled among the top"] == "6 of 6"
        assert row["is a TracInCPBase"] and row["is a DataInfluence"]
    assert all("(flipped)" in t for t in out["top titles"][:6])


def test_proponents_and_opponents():
    out = topic.proponents_opponents(test_index=0, k=3, projection_dim=0)
    found = out["found"]
    assert set(found) == {
        "TracInCP",
        "TracInCPFast",
        "TracInCPFastRandProj",
        "SimilarityInfluence (fc)",
    }
    for entry in found.values():
        assert len(entry["proponents"]) == 3
    # Without projection the random-projection variant is TracInCPFast.
    assert out["RandProj proponents shared with TracInCPFast"] == 1.0
    # The opponents of this correctly predicted horizontal bar are the
    # horizontal bars that were relabeled as something else.
    assert out["predicted"] == out["test label"] == "horizontal bar"
    opponents = found["TracInCP"]["opponents"]
    assert sum("(flipped)" in out["descriptions"][i] for i in opponents) >= 2
    assert torch.all(found["TracInCP"]["scores"][:-1] >= found["TracInCP"]["scores"][1:])


def test_brute_force_neighbors_return_largest_dot_products():
    nn_index = topic.BruteForceNeighbors()
    nn_index.setup(torch.eye(4))
    indices, scores = nn_index.get_nearest_neighbors(torch.tensor([[0.0, 3.0, 1.0, 0.0]]), k=2)
    assert indices.tolist() == [[1, 2]] and scores.tolist() == [[3.0, 1.0]]
