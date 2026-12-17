"""Check that core/13 shows what its comments claim about saving, loading and interop."""

from __future__ import annotations

import io
import mmap
import sys

import numpy as np
import pytest
import torch

from torch_tour.core import t13_serialization as topic


def test_file_format():
    out = topic.save_and_load(length=1000)
    records = {row["record"].split("/", 1)[1]: row for row in out["records"]}
    assert {"data.pkl", "byteorder", "version", "data/0", "data/1"} <= set(records)
    assert records["data/0"]["bytes"] == 4000 and records["data/1"]["bytes"] == 32
    assert all(row["64-byte aligned"] for row in out["records"])
    assert not any(row["compressed"] for row in out["records"])
    facts = out["facts"]
    assert facts["byteorder record"] == sys.byteorder
    assert facts["weights equal after load"] and facts["BytesIO round trip equal"]
    assert facts["dtypes kept"] == ["torch.float32", "torch.int64"]
    assert facts["file size (bytes)"] > facts["tensor bytes inside"]


def test_views_share_storage_and_save_it_whole():
    out = topic.views_and_storage(total=1000, view_length=5)
    sizes, facts = out["file sizes (bytes)"], out["facts"]
    assert facts["loaded small shares big's storage"] is True
    assert facts["loaded small.storage_offset()"] == 10
    assert facts["loaded small[0] after loaded big[10] = -1"] == -1.0
    assert facts["storage bytes behind a reloaded small view"] == 4000
    # The view writes the whole storage; the clone only its own 20 bytes.
    assert sizes["small view"] == sizes["big tensor"]
    assert sizes["big tensor"] - sizes["small view .clone()"] > 3900
    assert sizes["big + small view together"] - sizes["big tensor"] < 200


def test_weights_only_table():
    rows = {row["object"]: row for row in topic.weights_only_table()}
    loads = {name for name, row in rows.items() if row["weights_only=True"] == "loads"}
    assert {
        "tensor, dict, list, tuple",
        "OrderedDict (a state_dict)",
        "nn.Parameter",
        "sparse COO and CSR tensors",
        "torch.dtype, torch.device, torch.Size",
    } <= loads
    for name in (
        "nested tensor, jagged layout",
        "nested tensor, strided layout",
        "MaskedTensor",
        "numpy array",
        "dataclass instance",
        "whole nn.Module",
        "a function",
        "slice, range",
    ):
        assert rows[name]["weights_only=True"] == "UnpicklingError", name
        assert rows[name]["get_unsafe_globals_in_checkpoint"] != "(none)", name
    assert "RunConfig" in rows["dataclass instance"]["get_unsafe_globals_in_checkpoint"]
    assert "Linear" in rows["whole nn.Module"]["get_unsafe_globals_in_checkpoint"]


def test_safe_globals_are_scoped_and_restored():
    before = set(torch.serialization.get_safe_globals())
    out = topic.safe_globals_demo(lr=0.25)
    assert set(torch.serialization.get_safe_globals()) == before
    assert out["default load"].startswith("UnpicklingError")
    assert out["error suggests add_safe_globals"] is True
    assert out["loaded config"] == "RunConfig(lr=0.25, epochs=3)"
    assert out["RunConfig in get_safe_globals(): inside / after the with block"] == (True, False)
    assert out["after add_safe_globals: load works"] is True
    assert out["list restored"] is True
    assert sorted(out["needs"]) == [
        "torch_tour.core.t13_serialization.Phase",
        "torch_tour.core.t13_serialization.RunConfig",
    ]


def test_module_state():
    out = topic.module_state()
    assert "seen" in out["keys"] and "body.1.running_mean" in out["keys"]
    assert out["non-persistent buffer 'scratch' included"] is False
    assert out["sd['head.weight'] shares memory with the parameter"] is True
    assert out["sd['head.weight'].requires_grad"] is False
    assert out["whole module, weights_only load"].startswith("UnpicklingError")
    assert out["after load: same Parameter object"] is True
    assert out["strict=False: missing_keys"] == ["head.weight", "head.bias"]
    assert out["strict=False: unexpected_keys"] == ["extra"]
    assert out["shape mismatch"].startswith("size mismatch for weight")
    assert out["meta model, plain load: device"] == "meta"
    assert out["meta model, assign=True: device"] == "cpu"
    assert out["assign=True keeps nn.Parameter and requires_grad"] is True
    assert out["assign=True uses the loaded tensor's memory"] is True


def test_resume_reproduces_the_run_exactly():
    before = torch.random.get_rng_state()
    out = topic.checkpoint_resume(steps_before=8, steps_after=8)
    # The demo rewinds the global generator inside fork_rng only.
    assert torch.equal(before, torch.random.get_rng_state())
    losses, facts = out["losses"], out["facts"]
    assert losses["resumed from checkpoint"] == losses["uninterrupted"]
    assert losses["resumed without optimizer state"][8:] != losses["uninterrupted"][8:]
    assert facts["resumed losses equal uninterrupted"] is True
    assert facts["final parameters equal"] is True
    assert facts["per-parameter Adam state"] == ["step", "exp_avg", "exp_avg_sq"]
    assert facts["optimizer state_dict keys"] == ["state", "param_groups"]
    # 16 batches of 32 samples went through the resumed model's counter.
    assert facts["buffer 'seen' after resume"] == 16 * 32


def test_mmap_and_map_location():
    out = topic.mmap_and_map_location(megabytes=1)
    assert out["values equal"] is True
    assert out["get_default_mmap_options() is MAP_PRIVATE"] is True
    assert out["mmap=True with a BytesIO"].startswith("ValueError")
    assert out["mmap options restored"] is True
    assert torch.serialization.get_default_mmap_options() == getattr(mmap, "MAP_PRIVATE", None)
    assert out["map_location=meta: w shape, device"] == ((2**18,), "meta")
    assert out["map_location=callable saw locations"] == ["cpu", "cpu"]
    if sys.platform != "win32":
        assert out["b[0] in the file after writing 42 through MAP_PRIVATE"] == 0.0
        assert out["b[0] in the file after writing 7 through MAP_SHARED"] == 7.0
        assert out["zipfile.testzip() finds a bad CRC in"].endswith("data/1")


def test_serialization_helpers_restore_settings():
    out = topic.serialization_helpers()
    assert torch.serialization.get_crc32_options() is True
    assert torch.serialization.get_default_load_endianness() is None
    skipped, normal = out["file size, skip_data vs normal"]
    assert skipped == normal
    assert out["values loaded from the skip_data file"].tolist() == [0.0, 0.0, 0.0]
    assert out["load under skip_data: shape, dtype"] == ((1000,), "torch.float32")
    assert out["without CRC32: zip testzip() flags"] is not None
    assert out["without CRC32: torch.load still works"] is True
    assert out["after set_default_load_endianness(LITTLE)"] == "LoadEndianness.LITTLE"
    assert out["restored"] is True
    assert out["config.save.storage_alignment"] == 64


def test_dlpack_shares_memory_both_ways():
    out = topic.dlpack_exchange()
    expected = [[100.0, 1.0, 2.0], [3.0, 4.0, -1.0]]
    assert out["numpy array after tensor[0, 0] = 100"] == expected
    assert out["tensor after back[1, 2] = -1"] == expected
    assert out["torch.utils.dlpack.from_dlpack is the same function"] is True
    assert out["from_dlpack(array, copy=True) shares memory"] is False
    assert out["np view of a transposed tensor: strides (bytes)"] == (4, 16)
    assert out["to_dlpack capsule, first use shares"] is True
    assert out["the same capsule a second time"].startswith("RuntimeError")
    assert out["export a tensor that requires grad"].startswith("BufferError")
    assert out["export a tensor with the conjugate bit"].startswith("BufferError")
    assert out["ReadOnlyTensorWrapper -> NumPy writeable"] is False
    assert out["wrapped + 1"].startswith("RuntimeError")
    assert out["torch.from_dlpack(wrapper) then [0] = 9: source"][0] == 9.0
    assert out["read-only NumPy array after a write through torch"][0] == 7.0


def test_numpy_bridge():
    rows = {row["call"]: row for row in topic.numpy_bridge()}
    shared = {name for name, row in rows.items() if row["shares memory"] is True}
    copied = {name for name, row in rows.items() if row["shares memory"] is False}
    assert {"torch.from_numpy(a)", "torch.as_tensor(a)", "x.numpy()", "np.asarray(x)"} <= shared
    assert {"torch.tensor(a)", "torch.as_tensor(a, dtype=float32)", "np.array(x)"} <= copied
    assert rows["torch.from_numpy(a)"]["result dtype"] == "torch.float64"
    assert rows["np.array(x, copy=False)"]["note"].startswith("ValueError")
    assert rows["torch.from_numpy(a[::-1])"]["note"].startswith("ValueError")
    assert rows["x.numpy() on a tensor that requires grad"]["note"].startswith("RuntimeError")


def test_numpy_writes_are_visible_through_from_numpy():
    a = np.zeros(3)
    torch.from_numpy(a)[1] = 5.0
    assert a[1] == 5.0
    buffer = io.BytesIO()
    torch.save(torch.from_numpy(a), buffer)
    buffer.seek(0)
    # A saved tensor is a copy on disk: the reloaded one does not alias a.
    loaded = torch.load(buffer)
    loaded[0] = 1.0
    assert a[0] == 0.0


@pytest.mark.parametrize("name", ["slice, range", "numpy array"])
def test_weights_only_false_loads_trusted_files(name):
    obj = {"slice, range": (slice(1, 2), range(3)), "numpy array": np.ones(2)}[name]
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    buffer.seek(0)
    assert torch.load(buffer, weights_only=False) is not None
