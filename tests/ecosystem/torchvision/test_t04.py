"""Check that torchvision/04 shows what its comments claim about models and weights."""

from __future__ import annotations

import pytest

pytest.importorskip("torchvision")

from torch_tour.ecosystem.torchvision import t04_models as topic
from torch_tour.env import Unavailable


def test_registry_filters():
    out = topic.registry(module="classification", include="resnet*", exclude="*50*")
    assert out["names"] == ["resnet101", "resnet152", "resnet18", "resnet34"]
    counts = out["models per sub-package"]
    assert counts["classification"] == 80 and counts["optical_flow"] == 2


def test_every_family_has_a_matching_weights_enum():
    for name, enum in topic.family_table().items():
        weights = topic.models.get_model_weights(name)
        assert weights.__name__ == enum


def test_weights_metadata_and_preprocessing():
    out = topic.weights_api("resnet50")
    assert out["DEFAULT"] == "ResNet50_Weights.IMAGENET1K_V2"
    assert out["get_weight('<Enum>.DEFAULT') is DEFAULT"] is True
    assert out["categories"] == 1000
    # The preset resizes to 232, crops 224 and normalises.
    assert out["input shape -> preprocessed shape"] == ((3, 160, 160), (3, 224, 224))
    assert sum(row["default"] for row in out["checkpoints"]) == 1


def test_metadata_table_covers_every_classification_model():
    rows = topic.metadata_table()
    assert len(rows) == 80
    assert all(row["params (M)"] > 0 for row in rows)


def test_parameter_counts_match_metadata():
    rows = topic.family_speed(families=("squeezenet1_1", "googlenet"), size=32, repeats=1)
    assert all(row["matches metadata"] for row in rows)
    assert all(row["output"] == "(1, 1000)" for row in rows)


def test_fixed_size_models_get_their_own_input_size():
    (row,) = topic.family_speed(families=("vit_b_32",), size=32, repeats=1)
    assert row["input"] == 224


def test_pretrained_needs_the_download_switch():
    with pytest.raises(Unavailable, match="MB of weights"):
        topic.pretrained_inference()
