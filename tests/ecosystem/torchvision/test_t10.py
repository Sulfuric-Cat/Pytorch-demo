"""Check that torchvision/10 shows what its comments claim about feature extraction."""

from __future__ import annotations

import pytest

pytest.importorskip("torchvision")

from torch_tour.ecosystem.torchvision import t10_feature_extraction as topic


def test_node_names_include_function_calls():
    out = topic.graph_node_names("resnet18")
    assert out["nodes (train, eval)"] == (70, 70)
    assert "layer1.0.add" in out["function-call nodes (add, mul, flatten, cat)"]
    assert out["last nodes"][-1] == "fc"


def test_training_only_branches_show_up_in_the_train_graph():
    out = topic.graph_node_names("toy (training-only branch)")
    assert out["only in train"] == ["randn_like", "mul", "add"]
    assert out["warning"] is not None


def test_extracted_shapes_halve_per_stage():
    out = topic.extract_features()
    sizes = [out["shapes"][k][-1] for k in ("stem", "layer1", "layer2", "layer3", "layer4")]
    assert sizes == [64, 32, 16, 8, 4]
    assert out["fc is dropped (not needed)"] is True
    assert "avgpool" not in out["submodules kept"]


def test_hooks_agree_but_cannot_reach_functions():
    out = topic.hooks_vs_extractor()
    assert all(out["hook outputs equal extractor outputs"].values())
    assert out["only reachable through the extractor"]["flatten"] == (1, 512)
    assert out["hooks left on the model after removal"] == 0
