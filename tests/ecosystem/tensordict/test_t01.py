"""Check that tensordict/01 shows what its comments claim about batch sizes, keys and indexing."""

from __future__ import annotations

import pytest

pytest.importorskip("tensordict")

import tensordict
import torch

from torch_tour.ecosystem.tensordict import t01_basics as topic


def test_constructors_agree_on_batch_size():
    out = topic.construction(auto_batch_size=True)
    for name in ("from_dict", "from_namedtuple", "TensorDict.from_dataclass", "from_struct_array"):
        assert out[name]["batch_size"] == [4], name
    assert out["from_dataclass (a tensorclass)"]["type"] == "Transition_tc"
    assert out["TensorDict.from_dataclass"]["type"] == "TensorDict"
    # The ReLU has no parameters, so only layers 0 and 2 appear.
    assert set(out["from_module"]["leaves"]) == {"0.weight", "0.bias", "2.weight", "2.bias"}
    off = topic.construction(auto_batch_size=False)
    assert off["from_dict"]["batch_size"] == []


def test_batch_size_must_be_a_prefix():
    out = topic.batch_size_rule(envs=3, steps=4, batch_dims=1)
    assert out["batch_size set to the first 1 dims"] == [3]
    assert out["auto_batch_size_()"] == [3, 4]
    assert out["setting a non-prefix batch size"].startswith("RuntimeError")
    assert out["adding an entry with the wrong leading dims"].startswith("RuntimeError")
    assert all(dims == 1 for _, dims in out["layout"].values())


def test_nested_keys():
    out = topic.nested_keys()
    assert out['td["next", "obs"] is td.get(("next", "obs"))']
    assert out["flatten_keys()"][-1] == "next.obs"
    assert out["unflatten_keys() round trip"] and out["flatten_keys shares the tensors"]
    assert out['isinstance(("a", 1), NestedKey)'] is False
    assert out['td.get("missing")'] == "None"


def test_locking():
    out = topic.locking()
    assert out["is_locked"] and out['td["next"].is_locked']
    assert out["adding a key"].startswith("RuntimeError")
    assert out["inside `with td.unlock_()`"] is False and out["after the with block"] is True
    assert "done" in out["keys now"]


@pytest.mark.parametrize(
    ("index", "batch", "shares"),
    [
        ("td[0]", [4], True),
        ("td[:, 1:3]", [3, 2], True),
        ("td[None]", [1, 3, 4], True),
        ("td[torch.tensor([2, 0])]", [2, 4], False),
    ],
)
def test_indexing_views_and_copies(index, batch, shares):
    out = topic.indexing(index=index)
    assert out["batch_size after"] == batch
    assert out["obs shares memory with td"] is shares


def test_reshaping_keeps_feature_dims():
    out = topic.reshaping(op="permute(1, 0)")
    assert out["batch_size"] == "[3, 4] -> [4, 3]"
    assert out["leaf shapes"]["obs"] == "[3, 4, 5] -> [4, 3, 5]"
    assert out["obs shares storage"]
    assert topic.reshaping(op="expand(2, 3, 4)")["batch_size"] == "[3, 4] -> [2, 3, 4]"


def test_apply_family():
    out = topic.apply_family(scale=2.0)
    assert out["named_apply visited"] == ["obs", "action", "reward", ("next", "obs")]
    assert out["named_apply: obs pooled over features"]["obs"] == [3, 4]
    assert out["apply returning None for ints: keys"] == ["obs", "reward", ("next", "obs")]
    assert out["apply_ keeps the tensor objects"] and out["min reward after apply_(clamp)"] >= 0
    assert out["after filter_empty_()"] == ["obs", "action", "reward"]


def test_arithmetic_and_reductions():
    out = topic.arithmetic(dim='"feature"')
    assert out["(td + 1) - td is 1 for every leaf"]
    assert out['sum(dim="feature") batch_size'] == [3, 4]
    assert out['sum(dim="feature") leaf shapes'] == {"a": [3, 4], "b.c": [3, 4]}
    assert out["type(td == td.clone())"] == "TensorDict"
    assert topic.arithmetic(dim="None (all)")["sum(dim=None (all)) batch_size"] == []


def test_group_by_partitions_rows():
    out = topic.grouping(n=12, groups=3, seed=1)
    rows = [r for rows in out["rewards per group"].values() for r in rows]
    assert sorted(rows) == [float(i) for i in range(12)]
    for value, rewards in out["rewards per group"].items():
        assert all(out["task column"][int(r)] == value for r in rewards)
        assert rewards == sorted(rewards)  # original order kept


def test_set_versus_set_():
    out = topic.editing()
    assert out["after set: old reference is td['reward']"] is False
    assert out["after set_: old reference is td['reward']"] is True
    assert out["after set_: old reference sees 7"] == 7.0
    assert out["set_ on a missing key"].startswith("KeyError")
    assert out["update_ with a new key"].startswith("KeyError")
    assert out["select shares tensors"] and not out["clone shares obs"]


def test_utilities_restore_global_state():
    before = tensordict.get_printoptions()
    out = topic.utilities(repeat=3)
    assert tensordict.get_printoptions() == before
    assert out["compact inside / after"] == (False, True)
    assert len(out["timeit.print()"]) == 2
    assert out["expand_right((3,), (3, 2, 4)).shape"] == [3, 2, 4]
    assert out["is_tensor_collection(tensor)"] is False


def test_timeit_does_not_leave_handlers():
    import logging

    handlers = logging.getLogger("tensordict").handlers[:]
    topic.utilities(repeat=1)
    assert logging.getLogger("tensordict").handlers == handlers


def test_round_trip_conversions():
    out = topic.converting_back()
    assert out["to_dict()"] == {"x": "Tensor", "y": "dict"}
    assert "y_z" in out["to_struct_array() dtype"]
    assert torch.Size(out["to_namedtuple().y.z shape"]) == torch.Size([3, 2])
