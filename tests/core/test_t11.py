"""Check that core/11 shows what its comments claim about masked and nested tensors."""

from __future__ import annotations

import warnings

import pytest
import torch

from torch_tour.core import t11_masked_nested as topic


@pytest.fixture(autouse=True)
def _no_prototype_noise():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


def test_masked_basics():
    out = topic.masked_basics(keep=0.6, seed=0)
    data, mask = out["data"], out["mask"]
    assert out["isinstance(mt, torch.Tensor)"] is True
    assert out["is_masked_tensor(mt), is_masked_tensor(data)"] == (True, False)
    # Both constructors copy: a later write to data does not show.
    assert out["mt.get_data()[0, 0] after data[0, 0] = 99"] == out["value before the write"]
    assert out["as_masked_tensor shares memory with data"] is False
    filled = out["mt.to_tensor(0)"]
    assert torch.equal(filled[~mask], torch.zeros(int((~mask).sum())))
    # The demo wrote 99 into data[0, 0] after building the MaskedTensor.
    original = data.clone()
    original[0, 0] = out["value before the write"]
    assert out["mt.sum()"] == str(round(float(torch.where(mask, original, 0.0).sum()), 3))


def test_empty_rows_are_masked_not_zero():
    out = topic.masked_vs_nan_tricks(empty_row=True, garbage_under_mask=True, real_nan=False)
    rows = {row["method"]: row for row in out["table"]}
    assert rows["MaskedTensor"]["sum"].split(", ")[1] == "--"
    assert rows["torch.masked.* on a plain tensor + mask"]["sum"].split(", ")[1] == "0.0"
    assert rows["NaN fill + nansum / nanmean"]["mean"].split(", ")[1] == "nan"
    # Garbage under the mask leaks through multiplication (nan * 0, inf * 0).
    assert "nan" in rows["multiply by mask, divide by count"]["sum"].split(", ")[0]
    # The three mask-aware methods agree on the rows that have data.
    for method in ("MaskedTensor", "torch.masked.* on a plain tensor + mask"):
        assert (
            rows[method]["sum"].split(", ")[0]
            == rows["NaN fill + nansum / nanmean"]["sum"].split(", ")[0]
        )


def test_genuine_nan_is_dropped_by_nan_functions():
    out = topic.masked_vs_nan_tricks(empty_row=False, garbage_under_mask=False, real_nan=True)
    rows = {row["method"]: row for row in out["table"]}
    assert rows["MaskedTensor"]["sum"].startswith("[nan")
    assert rows["torch.masked.* on a plain tensor + mask"]["sum"].startswith("[nan")
    assert not rows["NaN fill + nansum / nanmean"]["sum"].startswith("[nan")


def test_masked_function_identities():
    rows = {row["function"]: row for row in topic.masked_functions(dim=1)}
    assert len(rows) == 19
    empty = {
        name.removeprefix("torch.masked."): row["fully masked slice gives"]
        for name, row in rows.items()
    }
    assert empty["sum"] == "0.0" and empty["prod"] == "1.0"
    assert empty["amax"] == "-inf" and empty["amin"] == "inf"
    assert empty["mean"] == "nan" and empty["logsumexp"] == "-inf"
    assert empty["softmax"] == "[nan, nan, nan, nan]"
    assert rows["torch.masked.argmax"]["result dtype"] == "float32"
    assert rows["torch.masked.sum"]["result"] == "[8.0, 0.0, 8.5]"
    # Unbiased: [1, 3, 4] has variance 7/3.
    assert rows["torch.masked.var"]["result"].startswith("[2.333")
    assert rows["torch.masked.cumsum"]["result"].startswith("[[1.0, 1.0, 4.0, 8.0]")
    # dim=0 transposes first, so the results are the same.
    by_column = {row["function"]: row["result"] for row in topic.masked_functions(dim=0)}
    assert by_column["torch.masked.sum"] == rows["torch.masked.sum"]["result"]


def test_masked_function_matches_nan_reference():
    data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    mask = torch.tensor([[True, False, True], [True, True, False]])
    nan_filled = torch.where(mask, data, torch.nan)
    assert torch.allclose(torch.masked.mean(data, 1, mask=mask), torch.nanmean(nan_filled, 1))
    assert torch.allclose(torch.masked.sum(data, 1, mask=mask), torch.nansum(nan_filled, 1))
    soft = torch.masked.softmax(data, 1, mask=mask)
    assert torch.allclose(soft.sum(1), torch.ones(2))
    assert (soft[~mask] == 0).all()


def test_mask_matching_rule():
    out = topic.masked_operations()
    assert out["a + masked_tensor(data, ~mask)"] == "ValueError: Input masks must match"
    assert out["a + b  (equal masks)"] == "[[11.0, --, 99.0], [176.0, 2.75, --]]"
    assert out["a.sqrt()"] == "[[1.0, --, 3.0], [4.0, 0.5, --]]"
    assert out["a + torch.ones(2, 3)"] == "[[2.0, --, 10.0], [17.0, 1.25, --]]"
    assert out["a.t()"] == "[[1.0, 16.0], [--, 0.25], [9.0, --]]"
    assert out["c.mul_(b)  (in place)"] == "[[10.0, --, 810.0], [2560.0, 0.625, --]]"
    assert out["a.norm()"].startswith("TypeError")
    assert out["torch.median(a)"].startswith("TypeError")


def test_where_gradient_nan_and_masked_gradient():
    out = topic.masked_gradients(threshold=0.0)
    grad = out["plain where: x.grad"]
    # exp(90) and exp(100) overflow float32; 0 * inf = nan in the unused branch.
    assert out["nan entries in x.grad"] == 2
    assert grad[-2:].isnan().all() and not grad[:-2].isnan().any()
    assert "nan" not in out["MaskedTensor: grad of the exp branch"]
    assert out["MaskedTensor: grad of the exp branch"].endswith("--]")
    assert out["mean of [1, --, 3, --]: plain grad"].tolist() == [0.5, 0.0, 0.5, 0.0]
    assert out["mean of [1, --, 3, --]: MaskedTensor grad"] == "[0.5, --, 0.5, --]"
    assert out["type(leaf.grad)"] == "MaskedTensor"
    # With every overflowing element in the chosen branch, no nan remains.
    assert topic.masked_gradients(threshold=105.0)["nan entries in x.grad"] == 0


def test_nested_construction():
    out = topic.nested_construction(lengths=(3, 5, 2), features=4)
    assert out["nt.offsets()"].tolist() == [0, 3, 8, 10]
    assert out["nt.values().shape  (rows packed back to back)"] == (10, 4)
    assert out["shapes from nt.unbind()"] == [(3, 4), (5, 4), (2, 4)]
    assert out["unbind()[0] is a view of values()"] is True
    assert out["nested_tensor copied the inputs"] is True
    assert out["nested_tensor_from_jagged shares values"] is True
    assert out["as_nested_tensor(dense) shares memory"] is True
    assert out["with holes: offsets [0, 2, 3, 6], lengths [1, 1, 2]"] == [
        [[0.0, 1.0]],
        [[4.0, 5.0]],
        [[6.0, 7.0], [8.0, 9.0]],
    ]
    assert out["default layout"] == "torch.strided"
    assert out["nt.layout, nt.is_nested"] == ("torch.jagged", True)
    assert out["strided.shape"].startswith("RuntimeError")
    assert out["strided layout, two ragged dims: shapes"] == [(2, 3), (4, 5)]
    assert out["jagged layout, two ragged dims"].startswith("RuntimeError")
    assert out["components of different dim"].startswith("RuntimeError")


def test_as_nested_tensor_keeps_autograd():
    a = torch.randn(2, 3, requires_grad=True)
    b = torch.randn(4, 3, requires_grad=True)
    nt = torch.nested.as_nested_tensor([a, b], layout=torch.jagged)
    (nt * 2).values().sum().backward()
    assert torch.equal(a.grad, torch.full((2, 3), 2.0))
    assert torch.equal(b.grad, torch.full((4, 3), 2.0))


def test_padded_conversions():
    out = topic.padded_conversions(padding=-1.0)
    padded = out["to_padded_tensor(nt, padding)"]
    assert padded.shape == (2, 3, 2)
    assert padded[1, 1:].eq(-1).all()
    assert out["strided: output_size=(2, 4, 3) gives shape"] == (2, 4, 3)
    assert out["jagged: output_size=(2, 4, 3) gives shape"] == (2, 4, 2)
    assert out["jagged: output_size=(2, 2, 2) (too small)"].shape == (2, 2, 2)
    assert "Truncation is not supported" in out["strided: output_size=(2, 2, 2) (too small)"]
    assert out["narrow result is contiguous"] is False
    assert out["view sees a later write to batch"] == 100.0
    assert out["after .contiguous(): values().shape"] == (10, 2)
    assert out["masked_select(arange(12).reshape(3, 4), x % 3 == 0)"] == [[0.0, 3.0], [6.0], [9.0]]


def test_nested_operations():
    out = topic.nested_operations()
    assert out["equals padded.sum(1) / lengths"] is True
    assert out["padded.mean(dim=1) is wrong for short rows"] is True
    assert out["softmax over the ragged dim: each sequence sums to 1"] == [1.0, 1.0, 1.0]
    assert out["nt + nested_tensor(same seqs)"].startswith("RuntimeError: cannot call binary")
    assert out["nt.sum(dim=0)"].startswith("RuntimeError")
    assert out["nn.Linear(4, 6)(nt).shape"].endswith(", 6])")


def test_padding_cost_accounting():
    out = topic.padding_cost(batch=8, mean_length=10, max_length=64, features=16)
    lengths = out["lengths"]
    assert out["real tokens"] == int(lengths.sum())
    assert out["longest sequence (padded width)"] == int(lengths.max())
    assert out["padded slots"] == 8 * int(lengths.max())
    stored, padded = out["costs"]["elements stored"]
    assert stored == out["real tokens"] * 16 and padded == out["padded slots"] * 16
    # values in float32 plus int64 offsets (batch + 1 of them).
    assert out["bytes: nested (values + offsets)"] == stored * 4 + 9 * 8
    nested_attn, padded_attn = out["costs"]["attention score entries"]
    assert nested_attn == int((lengths**2).sum()) <= padded_attn


def test_nested_attention():
    out = topic.nested_attention(heads=2)
    assert out["equals attention run per sequence"] is True
    assert out["equals padded input + key_padding_mask"] is True
    assert out["MHA fast path, strided NT: output shapes"] == [(3, 8), (5, 8), (2, 8)]
    assert out["TransformerEncoderLayer(strided NT) stays nested"] is True
    assert "training is enabled" in out["MHA in train mode, strided NT"]
    assert out["MHA in eval mode, jagged NT"].startswith("AssertionError")
    odd = topic.nested_attention(heads=1)
    assert odd["equals attention run per sequence"] is True
    assert "num_heads is not even" in odd["MHA fast path, strided NT"]
