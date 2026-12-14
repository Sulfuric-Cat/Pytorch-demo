"""Check that core/12 shows what its comments claim about torch.foreach."""

from __future__ import annotations

import pytest
import torch

from torch_tour.core import t12_foreach as topic


def test_module_has_90_public_functions():
    assert len(torch.foreach.__all__) == 90
    listed = {api.name.removeprefix("torch.foreach.") for api in topic.TOPIC.apis}
    assert set(torch.foreach.__all__) <= listed
    assert all(
        api.stability == "beta" for api in topic.TOPIC.apis if api.name.startswith("torch.foreach")
    )


def test_basics():
    out = topic.foreach_basics(scale=3.0)
    assert out["same as the Python loop"] is True
    assert out["type of the result"] == "tuple"
    assert out["foreach.add(inputs, scale)"] == [[4.0, 4.0], [3.0, 4.0, 5.0], [[3.0, 3.0]]]
    assert out["mul_ returns the inputs list itself"] is True
    assert out["storage unchanged by mul_"] is True
    assert out["inputs after mul_(inputs, scale)"] == [[3.0, 3.0], [0.0, 3.0, 6.0], [[0.0, 0.0]]]
    assert "positional-only" in out["foreach.add(inputs=..., other=...)"]
    assert "at least one tensor" in out["foreach.add([], 1.0)"]
    assert (
        "same number of elements" in out["foreach.add(inputs, [1.0, 2.0])  (3 tensors, 2 scalars)"]
    )
    assert out["torch._foreach_add(inputs, 1.0) equals foreach.add"] is True


def test_in_place_returns_a_tuple_input_too():
    inputs = (torch.ones(2), torch.ones(1))
    assert torch.foreach.zero_(inputs) is inputs
    assert all(int(x.count_nonzero()) == 0 for x in inputs)


def test_operand_forms():
    rows = {row["call"]: row["result"] for row in topic.operand_forms(alpha=2.0)}
    assert rows["add(inputs, [5, 50])  (scalar list)"] == "[[6.0, 6.0], [52.0, 52.0, 52.0]]"
    assert rows["add(inputs, tensor list, alpha=2.0)"] == "[[21.0, 41.0], [4.0, 6.0, 8.0]]"
    assert rows["add(inputs, tensor(5.), alpha=1)  (shared 0-D tensor)"] == (
        "[[6.0, 6.0], [7.0, 7.0, 7.0]]"
    )
    assert rows["add(inputs, 5, alpha=2.0)"].startswith("TypeError")
    assert rows["add(inputs, tensor([5., 50.]))"].startswith("RuntimeError")
    assert rows["addcmul(inputs, inputs, inputs, value=tensor([5., 50.]))"] == (
        "[[6.0, 6.0], [202.0, 202.0, 202.0]]"
    )
    assert (
        rows["pow(2.0, inputs)  (scalar base, list of exponents)"]
        == "[[2.0, 2.0], [4.0, 4.0, 4.0]]"
    )


@pytest.mark.parametrize("seed", [0, 1])
def test_gallery_covers_all_and_matches_the_loop(seed):
    rows = topic.foreach_gallery(seed=seed)
    assert sorted(row["function"].removeprefix("torch.foreach.") for row in rows) == sorted(
        torch.foreach.__all__
    )
    for row in rows:
        assert row["equals the loop"] is True, row["function"]
        # In-place variants hand back the input list; the others a new tuple.
        assert row["returns inputs"] is row["kind"].endswith("in place"), row["function"]
    shapes = {row["function"]: row["result shapes"] for row in rows}
    assert shapes["torch.foreach.exp"] == "[(3,), (2, 2), (4,)]"
    assert shapes["torch.foreach.norm"] == "[(), (), ()]"
    assert shapes["torch.foreach.mm"] == "[(1, 1), (1, 1), (1, 1)]"


def test_foreach_optimizers_reproduce_torch_optim():
    out = topic.optimizers_from_foreach(steps=20, lr=0.05, momentum=0.8)
    assert out["SGD: largest |difference| to torch.optim.SGD"] < 1e-6
    assert out["Adam: largest |difference| to torch.optim.Adam"] < 1e-6
    assert out["parameter tensors"] == 6
    for name, losses in out["loss"].items():
        assert losses[-1] < losses[0], name


def test_demo_leaves_global_rng_alone():
    before = torch.random.get_rng_state()
    topic.optimizers_from_foreach(steps=2)
    assert torch.equal(before, torch.random.get_rng_state())


def test_timing_rows_shape():
    rows = topic.loop_vs_foreach(repeats=2)
    assert [row["tensors"] for row in rows] == [10, 100, 1000]
    for row in rows:
        assert row["loop (µs per step)"] > 0 and row["foreach (µs per step)"] > 0
