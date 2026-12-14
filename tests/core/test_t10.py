"""Check that core/10 shows what its comments claim about sparse tensors."""

from __future__ import annotations

import pytest
import torch

from torch_tour.core import t10_sparse as topic
from torch_tour.env import Unavailable, capability


def test_layout_arrays():
    out = topic.layouts(block=2)
    parts = out["layouts"]
    assert parts["COO"]["indices()"].tolist() == [[0, 0, 2, 2, 3], [2, 5, 0, 3, 1]]
    # Row 1 is empty, so its pointer repeats.
    assert parts["CSR"]["crow_indices()"].tolist() == [0, 2, 2, 4, 5]
    assert parts["CSR"]["col_indices()"].tolist() == [2, 5, 0, 3, 1]
    assert parts["CSC"]["ccol_indices()"].tolist() == [0, 1, 2, 3, 4, 4, 5]
    assert parts["CSC"]["values()"].tolist() == [3.0, 5.0, 1.0, 4.0, 2.0]
    # 4 of the 6 two-by-two blocks hold a non-zero, and are stored whole.
    assert tuple(parts["BSR"]["values()"].shape) == (4, 2, 2)
    assert parts["BSR"]["crow_indices()"].tolist() == [0, 2, 4]
    facts = out["facts"]
    assert facts["COO"]["is_sparse"] is True and facts["CSR"]["is_sparse"] is False
    assert facts["CSR"]["is_sparse_csr"] is True
    # 5 values * 4 bytes + 10 indices * 8 bytes.
    assert facts["COO"]["bytes"] == 100 and facts["dense"]["bytes"] == 96
    # With 1x1 blocks BSR stores exactly the CSR elements.
    single = topic.layouts(block=1)["layouts"]
    assert single["BSR"]["values()"].flatten().tolist() == parts["CSR"]["values()"].tolist()


def test_every_constructor_builds_the_same_matrix():
    out = topic.constructors()
    built = {k: v for k, v in out.items() if isinstance(v, dict)}
    assert len(built) == 6
    assert all(v["equals the dense matrix"] for v in built.values())
    assert built["sparse_bsc_tensor(ccol, row, blocks)"]["layout"] == "torch.sparse_bsc"
    assert out["size inferred from indices [[0, 3], [2, 1]]"] == (4, 3)


def test_conversion_matrix():
    out = topic.conversions()
    names, matrix = out["names"], out["matrix"]
    cell = lambda a, b: matrix[names.index(a)][names.index(b)]  # noqa: E731
    assert all(cell(a, b) == "ok" for a in ("COO", "CSR", "CSC") for b in names)
    assert cell("BSR", "CSR") == "not supported" and cell("BSC", "CSC") == "not supported"
    assert cell("BSR", "COO") == "ok" and cell("BSR", "BSC") == "ok"
    facts = out["facts"]
    assert facts["BSR -> COO -> CSR works"] is True
    assert facts["csr.t().layout"] == "torch.sparse_csc"
    assert facts["dense.to_sparse() default layout"] == "torch.sparse_coo"


def test_hybrid_and_uncoalesced():
    out = topic.hybrid_and_uncoalesced()
    assert out["built without is_coalesced=True: is_coalesced()"] is False
    assert out["built with is_coalesced=True: is_coalesced()"] is True
    assert out["hybrid.sparse_dim(), hybrid.dense_dim()"] == (1, 1)
    assert out["hybrid.to_dense()"].tolist() == [[1, 2], [0, 0], [3, 4], [0, 0]]
    assert out["raw.is_coalesced()"] is False
    assert out["raw.to_dense()  (duplicates add up)"].tolist() == [[0, 3], [3, 0]]
    assert out["raw.indices()"].startswith("RuntimeError: Cannot get indices")
    assert out["coalesced indices"].tolist() == [[0, 1], [1, 0]]
    assert out["coalesced values"].tolist() == [3.0, 3.0]


def test_memory_break_even_points():
    out = topic.memory_vs_density(n=64)
    density, series = out["density"], out["bytes"]
    at = lambda name, d: series[name][density.index(d)]  # noqa: E731
    dense = 64 * 64 * 4
    assert set(series["dense"]) == {dense}
    assert at("COO", 0.1) < dense < at("COO", 0.33)
    assert at("CSR", 0.2) < dense < at("CSR", 0.5)
    assert series["CSR"] == series["CSC"]
    # A full matrix costs 5 times the dense size in COO: 20 bytes against 4.
    assert at("COO", 1.0) == 5 * dense
    assert all(a <= b for a, b in zip(series["COO"], series["COO"][1:], strict=False))


def test_sparse_operations():
    out = topic.sparse_ops()
    rows = {row["call"]: row for row in out["rows"]}
    dense = topic._example()
    assert rows["torch.sparse.mm(coo, dense)"]["result layout"] == "strided"
    assert torch.equal(rows["torch.sparse.mm(coo, dense)"]["result"], dense @ torch.ones(6, 2))
    assert rows["torch.sparse.mm(csr, csr')"]["result layout"] == "sparse_csr"
    assert torch.equal(rows["torch.sparse.mm(csr, csr')"]["result"], dense @ dense.T)
    assert rows["torch.sparse.sum(coo)"]["result"] == 15
    assert rows["torch.sparse.sum(coo, dim=0)"]["result layout"] == "sparse_coo"
    soft = rows["torch.sparse.softmax(coo, dim=1)"]["result"]
    # Rows with entries sum to 1 over those entries; the empty row stays zero.
    assert soft.sum(dim=1).tolist() == pytest.approx([1.0, 0.0, 1.0, 1.0])
    assert (soft[dense == 0] == 0).all()
    assert soft[0, 5].item() == pytest.approx(torch.softmax(torch.tensor([1.0, 2.0]), 0)[1])
    sampled = rows["torch.sparse.sampled_addmm(csr, ones(4, 3), ones(3, 6))"]["result"]
    assert torch.equal(sampled, dense + 3 * (dense != 0))
    assert rows["torch.smm(coo, dense)"]["result layout"] == "sparse_coo"
    diag = rows["torch.sparse.spdiags(diagonals, offsets=[0, 1], (3, 3))"]["result"]
    assert diag.tolist() == [[1, 5, 0], [0, 2, 6], [0, 0, 3]]
    system = 2 * torch.eye(3) + torch.diag(torch.ones(2), 1)
    assert torch.allclose(system @ out["solve"]["x"], torch.ones(3))


def test_only_zero_preserving_functions_accept_sparse_input():
    rows = topic.zero_preserving_functions()
    assert len(rows) == 37
    for row in rows:
        if row["f(0)"] != 0:
            assert row["COO"] == row["CSR"] == "not supported", row
        else:
            assert row["COO"] == row["CSR"] == "ok", row
    assert sum(row["f(0)"] != 0 for row in rows) == 6


def test_invariant_checks_and_restored_switch():
    out = topic.invariants()
    assert out["checks enabled by default"] is False
    assert out["check_invariants=False"] == "built without complaint"
    for key in (
        "check_invariants=True",
        "inside `with check_sparse_tensor_invariants():`",
        "after enable()",
    ):
        assert out[key].startswith("RuntimeError: size is inconsistent with indices"), key
    assert out["is_enabled() inside the block"] is True
    assert out["is_enabled() after the block"] is False
    assert "crow_indices" in out["sparse_csr_tensor([0, 1, 3], [0, 1], [1, 2])"]
    assert torch.sparse.check_sparse_tensor_invariants.is_enabled() is False


def test_timing_demo_reports_all_layouts():
    out = topic.matmul_timing(n=200, columns=4, repeats=1)
    assert set(out["milliseconds"]) == {"dense", "COO", "CSR"}
    assert all(len(v) == len(out["density"]) for v in out["milliseconds"].values())


def test_embedding_gradient_is_sparse_and_sparse_adam_touches_only_used_rows():
    out = topic.sparse_gradients(vocab=500, dim=8, batch=6)
    assert out["sparse gradient: layout, bytes"][0] == "torch.sparse_coo"
    assert out["dense gradient: layout, bytes"] == ("torch.strided", 500 * 8 * 4)
    # 5 distinct rows of 8 float32 values plus 5 int64 row numbers.
    assert out["sparse gradient: layout, bytes"][1] == 5 * 8 * 4 + 5 * 8
    assert out["sparse_dim(), dense_dim()"] == (1, 1)
    assert out["is_coalesced()"] is False
    assert out["rows in the gradient after coalesce()"] == out["distinct tokens in the batch"] == 5
    assert out["same numbers as the dense gradient"] is True
    assert out["rows changed by SparseAdam.step()"] == 5
    assert out["they are exactly the batch's tokens"] is True
    assert "SparseAdam" in out["Adam.step() on a sparse gradient"]
    assert out["SGD(weight_decay=0.01).step()"].startswith("RuntimeError")


def test_semi_structured_is_guarded():
    if capability("cuda").ok:
        try:
            out = topic.semi_structured()
        except Unavailable:
            return  # a CUDA build without cuSPARSELt
        assert out["mm(sparse, dense) matches mm(dense, dense)"] is True
    else:
        with pytest.raises(Unavailable):
            topic.semi_structured()
    assert topic.semi_structured.__demo__.requires == ("cuda",)
