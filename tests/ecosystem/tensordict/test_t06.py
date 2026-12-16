"""Check that tensordict/06 shows what it claims about functional calls, vmap and sharing."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("tensordict")

from torch_tour.ecosystem.tensordict import t06_interop as topic
from torch_tour.env import Unavailable, missing


def test_to_module_swaps_and_restores():
    out = topic.functional_calls(seed=1)
    assert out["output with zero weights (inside the with block)"] == 0.0
    assert out["output after to_module(return_swap=True)"] == 0.0
    restored = out["output after the block (weights restored)"]
    assert restored > 0 and out["output after putting the old weights back"] == restored
    assert out["func.grad equals autograd .grad"]
    assert out["grad keys"] == ["0.weight", "0.bias", "2.weight", "2.bias"]


def test_tensordict_params_registration():
    out = topic.params_module()
    assert out["named_parameters()"] == ["online.weight", "online.bias"]
    assert out["named_buffers()"] == ["target.weight", "target.bias"]
    assert out["the plain TensorDict attribute appears"] is False


def test_vmap_matches_a_loop():
    out = topic.vmapping(models=4, batch=6)
    assert out["vmap output shape"] == [4, 6, 1]
    assert out["vmap equals a Python loop"] and out["functional_vmap equals vmap"]
    assert out["vmap over a TensorDict's rows"] == [0.0, 4.0, 8.0]


def test_ensemble_outputs_have_a_copy_dimension():
    records = list(topic.train_ensemble(copies=3, steps=25))
    assert records[-1].curves["members"].shape[0] == 3
    assert records[-1].loss < records[0].loss


def test_compile_and_export_eager():
    out = topic.compile_and_export(backend="eager", batch=3)
    assert out["compiled equals eager"]
    assert out["exported module on a new batch size: shapes"] == ([5, 4], [5, 4])
    assert "aten.relu" in out["exported graph"]
    assert torch.compiler.is_compiling() is False


def test_inductor_is_guarded():
    gap = missing("inductor")
    if gap is not None:
        with pytest.raises(Unavailable):
            topic.compile_and_export(backend="inductor")


def test_fx_trace():
    out = topic.fx_trace()
    assert out["is a TDGraphModule"] and out["same result as the sequence"]
    assert "linear" in out["graph"]
    assert out["tracing a lambda module"].startswith("RuntimeError")


def test_worker_functions_are_importable_by_name():
    # Spawned processes find these by module and name; they must be top level.
    for fn in (topic._fill_shared, topic._fill_memmap, topic._square_chunk):
        assert getattr(topic, fn.__name__) is fn


def test_shared_memory_writes_are_seen():
    out = topic.share_between_processes(method="share_memory_", workers=1)
    assert out["is_shared()"]
    assert out["values written by the workers"] == [10.0]
    assert out["pids that wrote each row"][0] != out["parent pid"]
