"""Check that tensordict/03 shows what it claims about stacking, padding and packing."""

from __future__ import annotations

import pytest

pytest.importorskip("tensordict")

from torch_tour.ecosystem.tensordict import t03_stacking as topic


@pytest.mark.parametrize(("dim", "batch"), [(0, [2, 3]), (1, [3, 2])])
def test_dense_stack(dim, batch):
    out = topic.dense(dim=dim)
    assert out[f"stack(dim={dim}) batch_size"] == batch
    assert out["torch.stack gives the same"] and out["stack copies"]
    assert out["cat batch_size"] == [6]
    assert out["stack of different shapes"].startswith("RuntimeError")
    assert out["maybe_dense_stack(same shapes)"] == "TensorDict"
    assert out["maybe_dense_stack(different shapes)"] == "LazyStackedTensorDict"


def test_lazy_stack_keeps_the_samples():
    out = topic.lazy(n=4, max_len=8, read_as="as_list", seed=0)
    assert out["stack[1] is samples[1]"] and out["stack.tensordicts[0] is samples[0]"]
    assert out["samples[0] after stack[0]['tokens'].zero_()"] == [0] * out["lengths"][0]
    listed = out['get("tokens", as_list=True)']
    assert [len(t) for t in listed] == out["lengths"]
    padded = topic.lazy(n=4, max_len=8, read_as="as_padded_tensor")
    tensor = padded['get("tokens", as_padded_tensor=True)']
    assert tuple(tensor.shape) == (4, max(padded["lengths"]))
    nested = topic.lazy(n=4, max_len=8, read_as="as_nested_tensor")
    assert "jagged" in nested['get("tokens", as_nested_tensor=True)']


def test_heterogeneous_and_back_to_dense():
    out = topic.heterogeneous()
    assert out["keys() (common to all)"] == ["obs"]
    assert out["after append and insert: batch_size"] == [4]
    assert out["densify(): type, keys"] == ("TensorDict", ["extra", "obs"])
    rows = out["to_padded_tensor(padding=-1)['obs']"]
    assert [sum(v != -1.0 for v in row) for row in rows] == [1, 2, 3, 4]
    assert out["dense_stack_tds(equal shapes)"] == "TensorDict"


def test_padding_masks_match_lengths():
    out = topic.padding(n=5, max_len=7, seed=3)
    assert out["masks/tokens"].sum(1).tolist() == out["lengths"]
    assert out["unpad_sequence round trip"]
    assert out["pad batch_size"].endswith(f"[{out['lengths'][0] + 3}]")
    tokens = out["pad(sample 0, [1, 2], value=-1)['tokens']"]
    assert tokens[0] == -1 and tokens[-2:] == [-1, -1]


@pytest.mark.parametrize("spread", ["uniform", "long tail", "nearly equal"])
def test_memory_accounting(spread):
    out = topic.memory(n=32, max_len=50, features=4, spread=spread)
    sizes = out["bytes"]
    assert sizes["padded"] >= sizes["lazy stack"]
    # 8 bytes for tokens + 16 for 4 float32 features, per position.
    assert sizes["lazy stack"] == sum(out["lengths"]) * (8 + 16)
    assert sizes["padded"] == 32 * max(out["lengths"]) * (8 + 16)
    assert out["nested_tensor matches the lazy stack"]


def test_long_tail_pads_more_than_nearly_equal():
    tail = topic.memory(n=64, max_len=200, spread="long tail")["padding overhead"]
    equal = topic.memory(n=64, max_len=200, spread="nearly equal")["padding overhead"]
    assert tail > equal >= 1.0


def test_packing_round_trip():
    out = topic.packing(rows=5)
    assert out["flat shape"] == [5, 6]
    assert out["layout.keys (column order)"] == ["pos", ("sensors", "lidar"), "vel"]
    assert out["layout.offsets"] == [0, 1, 3]
    assert out["flat[0]"] == [0.0, 2.0, 2.0, 1.0, 1.0, 1.0]
    assert out["unpack(flat[:2]) batch_size"] == [2]
    assert out["equal layouts hash equal"]
