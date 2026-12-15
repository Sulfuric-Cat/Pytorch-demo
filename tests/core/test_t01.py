"""Check that core/01 shows what its comments claim. The smoke test only proves
the demos run; a study app must also be right."""

from __future__ import annotations

from torch_tour.core import t01_tensor_creation as topic


def test_which_constructors_share_memory():
    shares = {row["call"]: row["shares memory"] for row in topic.copy_or_share()}
    assert shares == {
        "torch.tensor(ndarray)": False,
        "torch.as_tensor(ndarray)": True,
        "torch.from_numpy(ndarray)": True,
        "torch.as_tensor(ndarray, dtype=float32)": False,
        "torch.frombuffer(bytearray, dtype=uint8)": True,
        "torch.tensor(list)": False,
    }


def test_promotion_rules():
    p = topic.promotion_matrix()
    cell = lambda a, b: p["matrix"][p["names"].index(a)][p["names"].index(b)]  # noqa: E731
    assert cell("uint8", "int8") == "int16"
    assert cell("int64", "float16") == "float16"
    assert cell("float32", "complex64") == "complex64"
    assert p["scalars"]["float16 tensor * 2.0 (python float)"] == "float16"
    assert p["scalars"]["int32 tensor + 1.5 (python float)"] == "float32"
    assert p["casts"]["can_cast(float32 -> int32)"] is False


def test_float32_cannot_hold_2_to_24_plus_1():
    rows = {row["dtype"]: row for row in topic.precision_loss(16777217.0)}
    assert rows["float32"]["exact"] is False and rows["float32"]["absolute error"] == 1.0
    assert rows["float64"]["exact"] is True and rows["int32"]["exact"] is True


def test_dtype_sizes():
    sizes = {row["dtype"]: row["bytes"] for row in topic.dtype_table()}
    assert sizes["bool"] == 1 and sizes["bfloat16"] == 2 and sizes["complex128"] == 16


def test_meta_device_computes_shapes_only():
    out = topic.meta_shapes(batch=2, size=64)
    assert out["x.device"] == "meta"
    assert list(out["layer outputs"].values())[-1] == (2, 10)


def test_print_options_summarise_long_tensors():
    out = topic.print_options(precision=1, edgeitems=1)
    assert "..." in out["custom: 2000 elements"]
    assert out["custom: 2000 elements"].count(",") < out["default: 2000 elements"].count(",")


def test_more_constructors_claims():
    out = topic.more_constructors(fill=2.5)
    assert out["full_like(int tensor, 2.5)"] == [2, 2, 2]
    assert out["ones_like(int tensor).dtype"] == "int64"
    assert out["empty_strided((2, 3), (1, 2)).stride()"] == (1, 2)
    assert out["empty_permuted((2, 3, 4), (0, 2, 1)).stride()"] == (12, 1, 3)
    assert out["asarray(ndarray) sees the later change"] is True
    assert out["asarray(ndarray, copy=True) sees it"] is False
    assert out["asarray(tensor) is the same object"] is True
    assert out["from_file(...) values"] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert out["from_file(shared=True): file now starts with"] == 42.0


def test_predicates_claims():
    rows = {row["input"]: row for row in topic.predicates()}
    assert rows["uint8 tensor"]["is_signed"] is False
    assert rows["complex64 tensor"]["is_complex"] is True
    assert rows["inference tensor"]["is_inference"] is True
    assert rows["float32 tensor"]["typename"] == "torch.FloatTensor"
    assert "ambiguous" in rows["is_nonzero / is_storage"]["typename"]
