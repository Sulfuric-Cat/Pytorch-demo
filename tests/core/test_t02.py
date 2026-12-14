"""Check that core/02 shows what its comments claim about sharing, strides and layout."""

from __future__ import annotations

import pytest
import torch

from torch_tour.core import t02_memory_layout as topic


def test_views_share_and_clone_does_not():
    rows = {row["tensor"]: row for row in topic.storage_and_views(3, 4)}
    assert all(r["shares base's storage"] for name, r in rows.items() if name != "base.clone()")
    assert rows["base.clone()"]["shares base's storage"] is False
    # data_ptr moves by offset * element size (float32 = 4 bytes).
    assert rows["base[1:]"]["storage_offset"] == 4
    assert rows["base[1:]"]["data_ptr - storage ptr (bytes)"] == 16
    assert rows["base.T"]["stride"] == (1, 4)
    assert rows["base[:, ::2]"]["stride"] == (4, 2)


@pytest.mark.parametrize(
    "view",
    [
        "original",
        "transpose",
        "slice with step",
        "one row",
        "one column",
        "diagonal",
        "expand a column",
    ],
)
def test_stride_formula_predicts_every_element(view):
    out = topic.stride_map(rows=3, cols=5, view=view)
    # The base holds its own storage positions, so formula and values must agree.
    assert torch.equal(out["positions"], out["values"])
    assert out["choices"].count(view) == 1


def test_stride_map_headers():
    assert topic.stride_map(3, 4, "transpose")["stride"] == (1, 4)
    assert topic.stride_map(3, 4, "diagonal")["stride"] == (5,)
    assert topic.stride_map(3, 4, "expand a column")["stride"] == (4, 0)
    assert topic.stride_map(3, 4, "one row")["storage_offset"] == 8
    with pytest.raises(ValueError):
        topic.stride_map(view="spiral")


def test_contiguity_rules():
    rows = {row["tensor"]: row for row in topic.contiguity(3, 4)}
    assert rows["base[1:]"]["is_contiguous"] is True
    assert rows["base[:, 1:]"]["is_contiguous"] is False
    assert rows["base.T"]["is_contiguous"] is False
    for row in rows.values():
        # contiguous() is a no-op exactly when the tensor is already contiguous.
        assert row["contiguous() returns self"] is row["is_contiguous"]
        assert row["contiguous() copied"] is (not row["is_contiguous"])


def test_view_fails_where_reshape_copies():
    out = topic.view_vs_reshape(3, 4)
    assert "Use .reshape" in out["base.T.view(-1)"]
    assert out["base.reshape(-1) shares storage"] is True
    assert out["base.T.reshape(-1) shares storage"] is False
    assert out["base.T.reshape(-1)"].tolist()[:4] == [0.0, 4.0, 8.0, 1.0]
    # 1.0f has the bit pattern 0x3F800000.
    assert out["base.view(torch.int32)[0, 1]"] == 0x3F800000


def test_sliding_windows_overlap():
    out = topic.sliding_windows(length=8, window=3, step=1)
    assert out["equals signal.unfold(0, window, step)"] is True
    assert out["shares storage"] is True
    assert out["elements in the view"] == 18 > out["elements in storage"]
    assert out["zeros(length) after add_(1) through its windows"].tolist() == [
        1,
        2,
        3,
        3,
        3,
        3,
        2,
        1,
    ]


def test_expand_allocates_nothing():
    out = topic.expand_vs_repeat(rows=3, times=5)
    assert out["expand stride"] == (1, 0)
    assert out["expand storage bytes"] == 12 and out["repeat storage bytes"] == 60
    assert out["row 0 of expand after column[0, 0] = 100"] == [100.0] * 5
    assert out["row 0 of repeat after column[0, 0] = 100"] == [0.0] * 5
    assert "single memory location" in out["expanded.add_(1)"]


def test_channels_last_changes_strides_not_shape():
    out = topic.memory_formats(channels=3, height=2, width=2)
    assert out["values equal"] is True
    assert out["stride contiguous_format"] == (12, 4, 2, 1)
    assert out["stride channels_last"] == (12, 1, 6, 3)
    assert out["y.is_contiguous()"] is False
    assert out["channel of each slot, channels_last"].tolist()[:6] == [0, 1, 2, 0, 1, 2]
    assert out["channel of each slot, contiguous_format"].tolist()[:6] == [0, 0, 0, 0, 1, 1]
    assert out["conv(y) is channels_last"] is True and out["conv(x) is channels_last"] is False
    assert out["y.contiguous() stride"] == (12, 4, 2, 1)
    assert out["channels_last_3d stride of (1, 2, 2, 2, 2)"] == (16, 1, 8, 4, 2)


def test_view_ops_share_and_non_views_do_not():
    rows = {row["op"]: row for row in topic.view_ops_table()}
    copies = {
        "reshape (transposed input)",
        "clone",
        "contiguous (transposed input)",
        "advanced indexing x[[0, 1]]",
        "boolean mask x[x > 5]",
        "flip",
        "repeat",
    }
    for name, row in rows.items():
        assert row["shares storage"] is (name not in copies), name
        # Sharing storage and seeing the write are the same fact, tested two ways.
        assert row["write shows in source"] is row["shares storage"], name


def test_copy_twins_never_share():
    for row in topic.copy_twins():
        assert row["same values as the view"] is True, row["function"]
        assert row["view shares storage"] is True, row["function"]
        assert row["copy shares storage"] is False, row["function"]


def test_clone_keeps_graph_detach_keeps_memory():
    out = topic.clone_detach()
    assert out["clone shares storage"] is False and out["clone requires_grad"] is True
    assert out["detach shares storage"] is True and out["detach requires_grad"] is False
    assert out["y after detached.zero_()"] == [0.0, 0.0, 0.0]
    assert "modified by an inplace operation" in out["backward after the write"]


def test_untyped_storage_counts_bytes():
    out = topic.untyped_storage(count=4)
    assert out["storage.nbytes()"] == 16 == out["len(storage) (bytes, not elements)"]
    assert out["hex of 1.0f"] == "0x3f800000"
    assert out["set_(storage, 1, (count // 2,), (2,))"].tolist() == [2.0, 4.0]
    assert out["shares storage with t"] is True
