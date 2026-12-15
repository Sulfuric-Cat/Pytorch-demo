"""Check that core/36 shows what its comments claim about ONNX export."""

from __future__ import annotations

import pytest
import torch

from torch_tour.core import t36_onnx as topic
from torch_tour.env import Unavailable, missing

pytestmark = pytest.mark.skipif(
    missing(*topic.TOPIC.requires) is not None, reason="needs onnx, onnxruntime and onnxscript"
)


def test_missing_library_is_unavailable_not_import_error():
    from torch_tour.env import Capability, _Missing

    placeholder = _Missing(Capability("lib:onnx", False, "not installed", "install it"))
    with pytest.raises(Unavailable):
        placeholder.load  # noqa: B018


def test_program_has_named_dynamic_batch_and_folded_batch_norm():
    out = topic.onnx_program_tour(batch=3, size=6)
    assert out["graph inputs"] == {"image": ["batch", 1, 6, 6]}
    assert out["graph outputs"] == {"probs": ["batch", 3]}
    assert "BatchNormalization" not in out["operators"]
    assert out["program(x) equals model(x)"] and out["runs at batch 6 too"]
    assert out["exported_program"] == "ExportedProgram"
    rows = {row["name"]: row for row in out["graph rows"]}
    assert rows["output: probs"]["op"] == "output"
    # The stdout progress lines were captured, not printed.
    assert "[torch.onnx] Translate the graph into ONNX... ✅" in out["exporter log"]


def test_onnxruntime_matches_torch_at_every_batch():
    out = topic.torch_vs_onnxruntime(batches="1,5")
    assert [row["output shape"] for row in out["runs"]] == [(1, 3), (5, 3)]
    assert all(row["max abs difference"] < 1e-5 for row in out["runs"])
    assert out["onnxruntime session"]["inputs"]["image"].endswith("['batch', 1, 8, 8]")
    assert out["verify_onnx_program"]["max_abs_diff"] < 1e-5


def test_optimizer_removes_nodes_and_metadata_dominates_size():
    out = topic.operator_histogram(model="conv net")
    counts = out["operator counts"]
    assert "BatchNormalization" in counts["optimize=False"]
    assert counts["optimize=True (default)"] == counts["after raw.optimize()"]
    assert out["facts"]["BatchNormalization survives optimization"] is False
    sizes = out["serialized bytes"]
    assert sizes["optimize=True (default)"] < sizes["optimize=False"]
    assert out["facts"]["both give the same result"]
    parts = out["facts"]["bytes of the optimized model by part"]
    assert parts["node metadata_props"] > parts["initializers (weights and constants)"]


def test_editing_the_program():
    out = topic.from_exported_program(axis_name="rows")
    assert out["input shape before rename_axes"].startswith("[s")
    assert out["input shape after rename_axes"] == "[rows,4]"
    assert out["after apply_weights: equals the other model"]
    assert not out["after apply_weights: equals the first model"]
    assert out["reference evaluator equals torch"]
    # Exporting an ExportedProgram skips the capture stage.
    assert not any("Obtain model graph" in line for line in out["stages run"])


def test_custom_nodes_export_but_do_not_run():
    out = topic.custom_operators(heads=1)
    assert out["is_in_onnx_export() seen in forward"] == {
        "eager call": False,
        "during export": True,
    }
    assert "custom_domain::FancyRelu" in out["symbolic: operators"]
    assert out["symbolic: opsets"]["custom_domain"] == 1
    assert "not a registered function/op" in out["running the custom node in onnxruntime"]
    assert out["ops.attention at the default opset"].startswith("VersionConverterError")
    assert out["attention: onnxruntime equals eager"] and out["rotary: onnxruntime equals eager"]
    assert out["attention in torch.export, before"] == ["onnx.Attention.opset23"]
    assert (
        "aten.scaled_dot_product_attention.default"
        in out["after run_decompositions(aten_decompositions())"]
    )


def test_custom_translation_and_export_error():
    out = topic.custom_translation()
    assert out["gelu, default translation"] == {"Gelu": 1}
    assert out["gelu, custom translation"] == {"Mul": 2, "Sigmoid": 1}
    assert out["data-dependent branch"].startswith("TorchExportError")
    assert torch.is_grad_enabled()
