"""Check that core/03 shows what its comments claim about indexing, joining and mutating."""

from __future__ import annotations

import pytest
import torch

from torch_tour.core import t03_indexing as topic


def test_basic_indexing_views_advanced_indexing_copies():
    rows = [
        r for r in topic.indexing_forms() if r["kind"] in {"basic", "integer array", "boolean mask"}
    ]
    assert len(rows) > 15
    for row in rows:
        assert row["is a view"] is (row["kind"] == "basic"), row["expression"]


def test_indexing_shapes():
    shape = {r["expression"]: r["result shape"] for r in topic.indexing_forms()}
    assert shape["x[1]"] == (4,) and shape["x[1:2]"] == (1, 4)
    assert shape["x[None]"] == (1, 3, 4)
    # Paired index arrays give one element per pair; broadcast arrays give the block.
    assert shape["x[[0, 2], [1, 3]]"] == (2,)
    assert shape["x[[[0], [2]], [1, 3]]"] == (2, 2)
    # Index arrays separated by a slice put their dimension first.
    assert shape["y[:, [0, 1], [0, 1]]  (y is 2x3x4)"] == (2, 2)
    assert shape["y[[0, 1], :, [0, 1]]  (y is 2x3x4)"] == (2, 3)


def test_negative_step_is_rejected():
    row = next(r for r in topic.indexing_forms() if r["expression"] == "x[::-1]")
    assert "step must be greater than zero" in row["result"]


def test_assignment_pitfalls():
    out = topic.index_assignment()
    assert out["x[[0, 2]][:, 0] = -1 changed x"] is False
    assert out["x[0:1][:, 0] = -1 changed x"] is True
    assert out["counts[[0, 0, 0, 2]] += 1"].tolist() == [1, 0, 1, 0]
    assert out["index_put_(..., accumulate=True)"].tolist() == [3, 0, 1, 0]
    assert out["int column after assigning [7.9, 8.9, 9.9]"].tolist() == [7, 8, 9]


def test_gather_reads_the_cells_its_index_names():
    out = topic.pick_by_index("gather(x, 1, index)")
    x, index, result = (out["panels"][k] for k in ("x", "index", "result"))
    for i in range(index.shape[0]):
        for j in range(index.shape[1]):
            assert result[i, j] == x[i, index[i, j]]
    assert int(out["used"].sum()) == 4  # one cell is read twice in two rows


@pytest.mark.parametrize("op", topic.pick_by_index()["choices"])
def test_every_read_op_only_returns_source_values(op):
    out = topic.pick_by_index(op)
    x, result = out["panels"]["x"], out["panels"]["result"]
    assert torch.isin(result, x).all()
    # Only narrow and select are views; everything else copies.
    assert out["result shares storage with x"] is (op.startswith(("narrow", "select")))


def test_take_along_dim_sorts_by_another_tensor():
    out = topic.pick_by_index("take_along_dim(x, keys.argsort(1), 1)")
    keys, order = out["panels"]["keys"], out["panels"]["index"]
    assert torch.equal(torch.take_along_dim(keys, order, 1), keys.sort(dim=1).values)


def test_find_positions_agree():
    out = topic.find_positions()
    assert out["argwhere(mask) is the same"] is True
    assert out["where(mask)"] == out["nonzero(mask, as_tuple=True)"]
    assert out["x[rows, cols]"].tolist() == [0, 3, 12, 21]
    padded = out["nonzero_static(mask, size=6, fill_value=-1)"]
    assert padded.shape == (6, 2) and padded[-1].tolist() == [-1, -1]
    assert out["unravel_index([0, 5, 11], (3, 4))"] == ([0, 1, 2], [0, 1, 3])


@pytest.mark.parametrize("op", topic.write_by_index()["choices"])
def test_write_ops_are_out_of_place(op):
    out = topic.write_by_index(op)
    assert out["base unchanged"] is True
    assert out["written"].any()


def test_scatter_collisions():
    plain = topic.write_by_index("scatter(base, 0, index, src)")["panels"]
    # scatter is gather backwards: reading the result at the index returns src.
    assert torch.equal(torch.gather(plain["result"], 0, plain["index"]), plain["src"])
    added = topic.write_by_index("scatter_add(base, 0, index, src)")["panels"]["result"]
    assert added[0, 0] == 11 + 21 and added[2, 3] == 24
    name = "scatter_reduce(base, 0, index, src, 'amax', include_self=False)"
    assert topic.write_by_index(name)["panels"]["result"][0, 0] == 21
    assert topic.write_by_index("index_add(base, 0, index, src)")["panels"]["result"][
        2
    ].tolist() == [32, 34, 36, 38]


def test_masked_scatter_uses_source_order():
    result = topic.write_by_index("base.masked_scatter(mask, src)")["panels"]["result"]
    assert result[result != 0].tolist() == [11, 12, 13, 14, 21, 22]


def test_segment_reductions_agree():
    out = topic.segment_sums()
    assert out["scatter_reduce 'sum'"].tolist() == [3.0, 12.0, 6.0]
    assert torch.equal(
        out["scatter_reduce 'sum'"], out["segment_reduce(data, 'sum', lengths=[2, 3, 1])"]
    )
    assert out["scatter_reduce 'mean' (include_self=False)"].tolist() == [1.5, 4.0, 6.0]
    assert out["index_reduce 'amin' (include_self=False)"].tolist() == [1.0, 3.0, 6.0]


def test_join_shapes():
    out = topic.joining()
    table = {row["function"]: row for row in out["table"]}
    assert table["cat(dim=0)"]["two (2, 3) inputs"] == (4, 3)
    assert table["stack(dim=0)"]["two (2, 3) inputs"] == (2, 2, 3)
    assert table["vstack"]["two (3,) inputs"] == (2, 3)
    assert table["hstack"]["two (3,) inputs"] == (6,)
    assert table["dstack"]["two (3,) inputs"] == (1, 3, 2)
    assert table["column_stack"]["two (3,) inputs"] == (3, 2)
    assert all(v is True for k, v in out["aliases"].items() if " is " in k)
    assert out["aliases"]["cat result shares storage with a"] is False


def test_split_integer_means_size_chunk_integer_means_count():
    out = topic.splitting(length=6, parts=4)
    sizes = {name: [p.numel() for p in pieces] for name, pieces in out["pieces"].items()}
    assert sizes["split(x, 4)  size 4 each"] == [4, 2]
    assert sizes["chunk(x, 4)"] == [2, 2, 2]  # fewer pieces than asked
    assert sizes["tensor_split(x, 4)"] == [2, 2, 1, 1]
    assert all(row["pieces are views"] for row in out["table"])


def test_reshape_family_views():
    rows = {row["call"]: row for row in topic.reshape_family()}
    copied = "reshape(permute(x, (2, 0, 1)), (6, 4))"
    for call, row in rows.items():
        assert row["is a view"] is (call != copied), call
    assert rows["squeeze(one)"]["result shape"] == (3, 4)
    assert rows["squeeze(one, 1)"]["result shape"] == (1, 3, 1, 4)
    assert rows["movedim(x, 0, -1)"]["result shape"] == (3, 4, 2)
    assert rows["permute(x, (2, 0, 1))"]["contiguous"] is False


def test_rearranging_values():
    out = topic.rearranging(shift=1, turns=1)
    assert out["roll(x, 1, dims=1)"].tolist() == [[2, 0, 1], [12, 10, 11]]
    assert out["roll(x, 1)"].tolist() == [[12, 0, 1], [2, 10, 11]]
    assert torch.equal(out["fliplr(x)"], out["x"].flip(1))
    assert torch.equal(out["flipud(x)"], out["flip(x, (0,))"])
    assert out["rot90(x, 1, (0, 1))"].tolist() == [[2, 12], [1, 11], [0, 10]]
    assert out["repeat_interleave(x, 2, dim=1)"][0].tolist() == [0, 0, 1, 1, 2, 2]
    # Four quarter turns are the identity.
    assert torch.equal(topic.rearranging(turns=4)["rot90(x, 4, (0, 1))"], out["x"])


def test_inplace_rules():
    out = topic.inplace_and_out()
    assert out["x.add_(1) returns x"] is True
    assert out["x._version before, after add_"] == (0, 1)
    assert out["x += 1 keeps the memory"] is True and out["x = x + 1 makes a new tensor"] is True
    assert out["torch.add(a, 10, out=buffer) is buffer"] is True
    assert out["buffer"].tolist() == [13.0, 14.0, 15.0]
    assert set(out["errors"]) == {
        "int_tensor.add_(0.5)",
        "zeros(3, 1).add_(ones(3, 4))",
        "leaf_requiring_grad.add_(1)",
    }
    assert out["zeros(2, 3, int64).copy_([1.9, 2.9, 3.9])"].tolist() == [[1, 2, 3], [1, 2, 3]]
