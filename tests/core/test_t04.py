"""Check that core/04 shows what its comments claim about math, broadcasting and reductions."""

from __future__ import annotations

import math

import pytest
import torch

from torch_tour.core import t04_math_ops as topic


def test_constants():
    out = topic.constants()
    assert out["torch.pi"] == math.pi and out["torch.e"] == math.e
    assert out["torch.nan == torch.nan"] is False
    assert out["torch.newaxis is None"] is True
    assert out["arange(3)[:, torch.newaxis].shape"] == (3, 1)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((3, 1), (4,), (3, 4)),
        ((3,), (3, 1), (3, 3)),  # the accidental outer product
        ((2, 1, 3), (4, 1), (2, 4, 3)),
        ((2, 3), (), (2, 3)),
    ],
)
def test_broadcasting_rule_matches_torch(a, b, expected):
    out = topic.broadcasting(a, b)
    assert out["result shape"] == expected
    # The step-by-step table must arrive at the same shape as torch does.
    assert tuple(step["result"] for step in out["steps"]) == expected
    assert tuple(out["a + b"].shape) == expected
    assert out["stretched a shares memory with a"] is True


def test_broadcasting_reports_incompatible_shapes():
    out = topic.broadcasting((2, 3), (3, 2))
    assert out["result shape"] is None and out["error"]
    assert [step["result"] for step in out["steps"]] == ["error", "error"]


def test_stretched_dims_have_stride_zero():
    out = topic.broadcasting((3, 1), (4,))
    assert out["broadcast_tensors(a, b)[0].stride()"] == (1, 0)
    assert out["broadcast_tensors(a, b)[1].stride()"] == (0, 1)


@pytest.mark.parametrize("family", topic.pointwise_gallery()["choices"])
def test_every_pointwise_family_evaluates(family):
    out = topic.pointwise_gallery(family, points=41)
    assert len(out["curves"]) >= 3
    for name, y in out["curves"].items():
        assert y.shape == out["x"].shape, name
        assert torch.isfinite(y).any(), name


def test_pointwise_values_and_domains():
    trig = topic.pointwise_gallery("trigonometric", points=5)  # x = -2pi, -pi, 0, pi, 2pi
    assert torch.allclose(trig["curves"]["cos"], torch.tensor([1.0, -1, 1, -1, 1]).double())
    inverse = topic.pointwise_gallery("inverse trigonometric", points=5)  # x = -2 .. 2
    assert inverse["curves"]["asin"].isnan().tolist() == [True, False, False, False, True]
    rounding = topic.pointwise_gallery("rounding", points=11)  # x = -2.5, -2.0, ... 2.5
    assert rounding["curves"]["round"].tolist()[:2] == [-2.0, -2.0]  # half to even
    assert rounding["curves"]["round"].tolist()[-1] == 2.0
    assert torch.equal(rounding["curves"]["fix"], rounding["curves"]["trunc"])
    powers = topic.pointwise_gallery("powers and roots", points=5)
    assert powers["curves"]["float_power(x, 0.5)"].dtype == torch.float64


@pytest.mark.parametrize("family", topic.binary_gallery()["choices"])
def test_every_binary_family_evaluates(family):
    out = topic.binary_gallery(family, points=8)
    for name, z in out["surfaces"].items():
        assert z.shape == (8, 8), name


def test_fmod_and_remainder_signs():
    out = topic.binary_gallery("division and remainder", points=8)["surfaces"]
    axis = torch.linspace(-3, 3, 8, dtype=torch.float64)
    x, y = torch.meshgrid(axis, axis, indexing="xy")
    # fmod follows the dividend's sign, remainder the divisor's.
    assert ((out["fmod"] == 0) | (out["fmod"].sign() == x.sign())).all()
    assert ((out["remainder"] == 0) | (out["remainder"].sign() == y.sign())).all()
    assert torch.equal(out["floor_divide"], out["div(rounding_mode='floor')"])


def test_aliases_are_identical():
    rows = topic.aliases()
    assert len(rows) == 20
    assert all(row["identical results"] for row in rows)


def test_division_modes_on_negative_operands():
    row = next(r for r in topic.division_modes() if (r["a"], r["b"]) == (-7, 2))
    assert row["a / b  (div, true_divide)"] == -3.5
    assert row["div(rounding_mode='trunc')"] == -3
    assert row["div(rounding_mode='floor')"] == -4 == row["a // b  (floor_divide)"]
    assert row["fmod(a, b)"] == -1 and row["a % b  (remainder)"] == 1
    for r in topic.division_modes():
        # The identities stated in the comments.
        assert r["div(rounding_mode='trunc')"] * r["b"] + r["fmod(a, b)"] == r["a"]
        assert r["a // b  (floor_divide)"] * r["b"] + r["a % b  (remainder)"] == r["a"]


def test_bitwise_results_match_python():
    rows = {r["operation"]: r for r in topic.bitwise_and_logical(a=12, b=10, shift=2)}
    assert rows["bitwise_and(a, b)   a & b"]["value"] == 12 & 10
    assert rows["bitwise_or(a, b)    a | b"]["value"] == 12 | 10
    assert rows["bitwise_xor(a, b)   a ^ b"]["value"] == 12 ^ 10
    assert rows["bitwise_not(a)      ~a"]["value"] == ~12
    assert rows["bitwise_not(a)      ~a"]["bits (int8)"] == "11110011"
    assert rows["bitwise_right_shift(-a, 2)"]["value"] == -12 >> 2
    assert rows["logical_xor(a, b)"]["value"] is False


def test_float_tools():
    out = topic.float_tools()
    assert out["nextafter(1, 2) - 1"] == out["finfo(float32).eps"]
    assert out["frexp(10.0)"] == (0.625, 4) and out["ldexp(mantissa, exponent)"] == 10.0
    assert out["signbit(-0.0)"] is True and out["sign(-0.0)"] == 0.0
    assert out["round([0.5, 1.5, 2.5])"] == [0.0, 2.0, 2.0]
    assert math.isinf(out["sqrt(x*x + y*y) for the same"])
    assert out["hypot(3e30, 4e30)"] == pytest.approx(5e30, rel=1e-6)
    assert out["logaddexp(-1000, -1000)"] == pytest.approx(-1000 + math.log(2), abs=1e-3)
    assert out["xlogy(0, 0)"] == 0.0 and math.isnan(out["0 * log(0)"])


def test_fused_arithmetic():
    out = topic.fused_arithmetic(weight=0.25)
    assert out["addcmul(t, a, b, value=0.5)"].tolist() == [5.0, 10.0, 15.0]
    assert out["addcdiv(t, a, b, value=0.5)"].tolist() == [1.25, 2.5, 3.75]
    assert torch.allclose(out["lerp(t, a, 0.25)"], out["t + w * (a - t)"])
    assert out["softmax sums to"] == pytest.approx(1.0)


@pytest.mark.parametrize(("dim", "keepdim"), [(None, False), (0, False), (0, True), (1, True)])
def test_reduction_shapes(dim, keepdim):
    out = topic.reductions(dim=dim, keepdim=keepdim)
    expected = {
        (None, False): (),
        (0, False): (4,),
        (0, True): (1, 4),
        (1, True): (3, 1),
    }[(dim, keepdim)]
    rows = {row["reduction"]: row for row in out["table"]}
    for name in ("sum", "mean", "amax", "argmax", "median (values)", "logsumexp", "std"):
        assert rows[name]["result shape"] == expected, name
    # count_nonzero has no keepdim argument, so its shape ignores the switch.
    plain = {None: (), 0: (4,), 1: (3,)}[dim]
    assert rows["count_nonzero (x > 4)"]["result shape"] == plain


def test_reduction_values():
    rows = {row["reduction"]: row["result"] for row in topic.reductions(dim=0)["table"]}
    assert rows["sum"] == [11.0, 10.0, 19.0, 16.0]
    assert rows["argmax"] == [1, 2, 0, 1]
    assert rows["aminmax -> (min, max)"] == [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 9.0, 8.0]]
    assert topic.reductions()["x - x.mean(dim=1, keepdim=True) has row sums"] == [0.0, 0.0, 0.0]


def test_reduction_details():
    out = topic.reduction_details()
    assert out["grad of amax([1, 3, 3, 2])"] == [0.0, 0.5, 0.5, 0.0]
    assert out["grad of max([1, 3, 3, 2], dim=0).values"] == [0.0, 1.0, 0.0, 0.0]
    assert out["median([1, 2, 3, 4])"] == 2.0 and out["quantile([1, 2, 3, 4], 0.5)"] == 2.5
    assert out["std([1, 2, 3, 4])"] > out["std(..., correction=0)"]
    assert out["sum([])"] == 0.0 and out["prod([])"] == 1.0
    assert out["all([])"] is True and out["any([])"] is False and math.isnan(out["mean([])"])
    assert math.isinf(out["log(sum(exp([1000, 1000])))"])
    assert out["logsumexp([1000, 1000])"] == pytest.approx(1000 + math.log(2), rel=1e-6)


def test_nan_aware_reductions():
    for row in topic.nan_reductions()[:-1]:
        assert math.isnan(row["plain"]), row["reduction"]
        assert not math.isnan(row["nan-aware"]), row["reduction"]
    last = topic.nan_reductions()[-1]
    assert last["plain"] == 1 and last["nan-aware"] == 2  # argmax lands on the nan


def test_order_statistics():
    out = topic.order_statistics(k=3)
    assert out["sort(x).values"].tolist() == [1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 9.0]
    assert out["sort(x).indices"].tolist()[:2] == [1, 3]  # stable: the two 1s keep their order
    assert out["argsort(x) is sort(x).indices"] is True
    assert out["topk(x, 3).values"].tolist() == [9.0, 6.0, 5.0]
    assert out["kthvalue(x, 3)"][0] == 2.0
    q = out["quantile(x, 0.4) by interpolation"]
    assert q["lower"] == 2.0 and q["higher"] == 3.0 and q["midpoint"] == 2.5
    assert q["lower"] < q["linear"] < q["higher"]
    assert out["mode(x)"] == 1.0 and out["msort equals sort(dim=0).values"] is True
    assert topic.order_statistics(descending=True)["sort(x).values"][0] == 9.0


def test_comparisons():
    out = topic.comparisons()
    assert out["eq(a, b)   a == b"] == [True, False, False, False]
    assert out["ne(a, b)   a != b"][-1] is True  # nan != nan
    assert out["equal(a, a.clone())  (contains nan)"] is False
    assert out["0.1 + 0.2 == 0.3  (float64)"] is False and out["isclose(0.1 + 0.2, 0.3)"] is True
    assert out["allclose(a, a)"] is False and out["allclose(a, a, equal_nan=True)"] is True
    assert out["isfinite"] == [True, False, False, False]
    assert math.isnan(out["maximum(a, [0, 0, 0, 0])"][-1])
    assert out["fmax(a, [0, 0, 0, 0])"][-1] == 0.0


def test_counting():
    out = topic.counting(bins=6)
    assert out["unique(labels)"].tolist() == [1, 2, 3] and out["counts"].tolist() == [2, 1, 3]
    assert out["values[inverse] == labels"] is True
    assert out["unique_consecutive([1, 1, 2, 2, 2, 1])"] == ([1, 2, 1], [2, 3, 1])
    assert out["bincount(labels, minlength=6)"].tolist() == [0, 2, 1, 3, 0, 0]
    assert torch.equal(out["histc(samples, bins, -3, 3)"], out["histogram(...).hist"])
    assert out["histogram(...).bin_edges"].numel() == 7
    assert out["histogram(density=True) integrates to"] == pytest.approx(1.0)
    assert out["histogramdd(points, bins=[2, 3]).hist"].sum() == 200
    assert torch.equal(
        out["bucketize(queries, [1, 3, 5, 7, 9])"], out["searchsorted([1, 3, 5, 7, 9], queries)"]
    )
    assert out["bucketize(..., right=True)"].tolist() == [0, 1, 2, 5, 5]


def test_cumulative_identities():
    out = topic.cumulative(steps=40, seed=3)
    assert torch.allclose(out["diff(walk, prepend=0)"], out["step"], atol=1e-5)
    assert (out["cummax(walk).values"] >= out["cumsum(step)"]).all()
    assert (out["cummin(walk).values"] <= out["cumsum(step)"]).all()
    assert (out["cummax(walk).values"].diff() >= 0).all()
    assert torch.allclose(out["logcumsumexp(step)"], out["log(cumsum(exp(step)))"], atol=1e-4)
    assert out["gradient(walk)"].shape == out["step"].shape
    assert out["diff(walk, n=2)"].numel() == 38


def test_einsum_agrees_with_named_functions():
    rows = topic.einsum_table()
    assert len(rows) == 15 and all(row["agree"] for row in rows)


def test_grids():
    out = topic.grids_and_combinations(n=3)
    assert out["meshgrid(xs, ys, indexing='ij')[0]"].shape == (3, 2)
    assert out["meshgrid(xs, ys, indexing='xy')[0]"].shape == (2, 3)
    assert out["cartesian_prod(xs, ys)"].shape == (6, 2)
    assert out["combinations(xs, r=2)"].shape == (3, 2)
    assert out["combinations(xs, r=2, with_replacement=True)"].shape == (6, 2)
    assert out["number of strictly upper entries"] == 3
    assert out["vander([1, 2, 3], N=3)"].tolist() == [[1, 1, 1], [4, 2, 1], [9, 3, 1]]


def test_triangles_and_diagonals():
    out = topic.triangles_and_diagonals(offset=1)
    m = out["m"]
    assert torch.equal(out["tril(m, 1)"] + out["triu(m, 1)"] - torch.diag(torch.diag(m, 1), 1), m)
    assert out["diagonal(m, 1)"].tolist() == [2, 7, 12]
    assert out["diag(v, 1)"].shape == (4, 4)
    assert out["diag_embed([[1, 2, 3], [4, 5, 6]])"].shape == (2, 3, 3)
    assert out["trace(m)"] == 34
    assert out["block_diag(ones(2, 2), [[7]], v)"].shape == (4, 6)


def test_statistics_and_distances():
    out = topic.statistics_and_distances()
    corr = out["corrcoef(variables)"]
    assert torch.allclose(corr.diagonal(), torch.ones(3), atol=1e-5)
    assert corr[0, 1] > 0.9 and abs(corr[0, 2]) < 0.3
    assert out["cdist(points, centers)"].tolist() == [[0.0, 10.0, 3.0], [5.0, 5.0, 4.0]]
    assert out["cross([1, 0, 0], [0, 1, 0], dim=-1)"].tolist() == [0.0, 0.0, 1.0]
    renormed = out["renorm(rows, p=2, dim=0, maxnorm=1)"]
    # The long row is scaled to norm 1, the short one is left alone.
    assert renormed.norm(dim=1).tolist() == pytest.approx([1.0, 0.5], abs=1e-4)
    assert out["gcd([12, 18], [8, 27])"].tolist() == [4, 9]
    assert out["atleast_3d(ones(3)).shape"] == (1, 3, 1)
