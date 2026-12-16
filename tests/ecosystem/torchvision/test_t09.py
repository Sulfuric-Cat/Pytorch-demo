"""Check that torchvision/09 shows what its comments claim about datasets."""

from __future__ import annotations

import pytest

pytest.importorskip("torchvision")

from torch_tour.ecosystem.torchvision import t09_datasets as topic
from torch_tour.env import Unavailable


def test_fake_data_is_deterministic_per_index():
    a = topic.fake_data(n=8, seed=5)
    b = topic.fake_data(n=8, seed=5)
    assert a["labels of the first batch"] == b["labels of the first batch"]
    assert a["item type without transform"] == "PIL.Image.Image"
    assert a["batch shape"] == (8, 3, 32, 32)


def test_image_folder_classes_are_sorted_folder_names():
    out = topic.image_folder(per_class=2)
    assert out["classes"] == ["disc", "rectangle", "triangle"]
    assert out["targets"] == [0, 0, 1, 1, 2, 2]
    assert out["is_valid_file keeps"] == 3
    assert [t for _, t in out["DatasetFolder items"]] == [0, 1, 2]


def test_vision_dataset_transform_styles():
    out = topic.custom_vision_dataset()
    assert out["item with transform/target_transform"][1] == "RECTANGLE"
    assert out["transforms type"] == "StandardTransform"
    assert "Only transforms or transform/target_transform" in out["passing both styles"]
    assert "Objects: rectangle, disc, triangle" in out["repr"]


def test_wrapper_turns_voc_xml_into_tv_tensors():
    out = topic.wrap_for_v2()
    assert out["raw item"][1] == "dict"
    assert out["boxes type"] == "BoundingBoxes"
    # VOC class indices: tvmonitor 20, dog 12, boat 4.
    assert out["labels (VOC class indices)"] == [20, 12, 4]


def test_catalogue_lists_every_documented_dataset():
    rows = topic.catalogue()
    names = {r["dataset"] for r in rows}
    assert {"MNIST", "CIFAR10", "Kinetics", "Sintel", "CocoDetection", "ImageFolder"} <= names
    assert len(topic._all_names()) >= 68


def test_downloads_need_the_switch():
    with pytest.raises(Unavailable, match="data/torchvision"):
        topic.real_dataset()
