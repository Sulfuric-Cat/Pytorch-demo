"""Check that torchrec/01 shows what its comments claim about jagged layouts."""

from __future__ import annotations

import logging

import pytest

pytest.importorskip("torchrec")

import torch

from torch_tour.ecosystem.torchrec import t01_sparse as topic


def test_import_leaves_logging_untouched():
    root = logging.getLogger()
    before = (list(root.handlers), list(root.filters))
    with topic.quiet_torchrec_logs():
        assert len(root.filters) == len(before[1]) + 1
    assert (list(root.handlers), list(root.filters)) == before


def test_jagged_tensor_offsets_and_dense_views():
    out = topic.jagged_tensor(lengths="2,0,3,1", pad_to=2)
    assert out["offsets"] == [0, 2, 2, 5, 6]
    assert out["values"].tolist() == [10, 11, 12, 13, 14, 15]
    # Row 2 has three ids, so desired_length=2 drops one; empty rows are all padding.
    assert out["padded"].tolist() == [[10, 11], [-1, -1], [12, 13], [15, -1]]
    facts = out["facts"]
    assert facts["ids lost by truncation"] == 1
    assert facts["values[offsets[i]:offsets[i+1]] == to_dense()[i]"] is True
    assert facts["from_dense(to_dense()) round trip"] is True
    assert facts["from_dense_lengths(padded, lengths) round trip"] is True
    assert facts["offsets cached before .offsets()"] is False
    assert facts["offsets cached after .offsets()"] is True
    assert facts["weights_or_none() of an unweighted JT"] is None


def test_kjt_is_key_major():
    out = topic.keyed_jagged_tensor(keys=("a", "b"), batch_size=4, max_ids=2, seed=1)
    facts = out["facts"]
    assert facts["stride() (batch size)"] == 4
    assert len(out["lengths"]) == 8
    lengths = torch.tensor(out["lengths"]).view(2, 4)
    assert facts["length_per_key()"] == lengths.sum(1).tolist()
    assert facts["offset_per_key()"] == [0, *torch.cumsum(lengths.sum(1), 0).tolist()]
    # The first key's ids come first in the buffer (they are tagged 100+).
    n_a = facts["length_per_key()"][0]
    assert all(100 <= v < 200 for v in out["values"][:n_a].tolist())
    assert facts["kjt[key].values() is a view of kjt.values()"] is True
    assert facts["from_offsets_sync gives the same lengths"] is True
    assert facts["index_per_key()"] == {"a": 0, "b": 1}


def test_kjt_operations():
    out = topic.kjt_operations(order="item,user")
    assert out["permuted"] == {"keys": ["item", "user"], "values": [20, 21, 22, 23, 10, 11, 12]}
    assert [part["keys"] for part in out["split"]] == [["user"], ["item"]]
    assert out["concat"]["keys"] == ["user", "item", "page"]
    facts = out["facts"]
    assert facts["plain constructor: length_per_key_or_none()"] is None
    assert facts["after sync(): length_per_key_or_none()"] == [3, 4]
    assert facts["after unsync(): offset_per_key_or_none()"] is None
    assert facts["concat(weighted, unweighted)"].startswith("ValueError")
    assert facts["VBE: variable_stride_per_key()"] is True
    assert facts["VBE: stride_per_key()"] == [2, 3]
    assert facts["VBE: stride() (the full batch)"] == 3
    assert facts["weights follow the permutation"] is True
    assert topic.kjt_operations(order="item,item,user")["permuted"]["keys"] == [
        "item",
        "item",
        "user",
    ]


def test_keyed_tensor_regroup():
    out = topic.keyed_tensor(batch_size=2, dims=(2, 3, 1))
    facts = out["facts"]
    assert facts["values() shape"] == (2, 6)
    assert facts["offset_per_key()"] == [0, 2, 5, 6]
    assert facts["regroup shapes"] == [(2, 4), (2, 4)]
    assert out["grouped"][0][0].tolist() == [0, 1, -1, -1]
    assert out["grouped"][1][0].tolist() == [10, 11, 12, 20]
    assert facts["KTRegroupAsDict == regroup_as_dict"] is True


def test_padding_costs_more_than_jagged():
    facts = topic.padding_cost(batch_size=256, alpha=1.2, seed=3)["facts"]
    assert facts["padded shape"] == (256, facts["longest row"])
    assert facts["padded bytes"] == 256 * facts["longest row"] * 8
    assert facts["padded / jagged"] > 2
    # size_in_bytes also counts the offsets (batch + 1 int64 entries).
    assert (
        facts["JaggedTensor.size_in_bytes()"] == facts["jagged bytes (values + lengths)"] + 257 * 8
    )
