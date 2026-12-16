"""Check that torchdata/02 shows what it claims about StatefulDataLoader."""

from __future__ import annotations

import pickle

import pytest

pytest.importorskip("torchdata")

from torch_tour.ecosystem.torchdata import t02_stateful_dataloader as topic


def test_drop_in_same_batches_with_the_same_sampler():
    out = topic.drop_in(n=10, batch_size=4, seed=0)
    assert out["identical with the same sampler"]
    assert out["isinstance(stateful, DataLoader)"]
    assert out["DataLoader has state_dict"] is False
    flat = [v for b in out["shuffle=True, generator=g: StatefulDataLoader"] for v in b]
    assert flat == out["RandomSampler(generator=g) order"]


@pytest.mark.parametrize("kind", list(topic._KINDS))
@pytest.mark.parametrize("stop", [0, 2, 7])
def test_resume_is_exact_in_process(kind, stop):
    out = topic.resume(kind=kind, n=17, batch_size=3, stop_after=stop, seed=1)
    assert out["before + after == uninterrupted"]
    assert len(out["before the checkpoint"]) == min(stop, len(out["uninterrupted"]))


def test_state_holds_the_custom_hooks():
    shuffled = topic.resume(kind="map-style, shuffled", n=20, batch_size=3, stop_after=3)
    assert shuffled["state_dict"]["dataset_state"] == {"reads": 9}
    sampler = topic.resume(kind="custom sampler", n=20, batch_size=3, stop_after=3)
    assert sampler["state_dict"]["_sampler_iter_state"]["sampler_state"] == {"yielded": 9}
    stream = topic.resume(kind="iterable", n=20, batch_size=3, stop_after=3)
    assert stream["state_dict"]["dataset_state"] == {"next_value": 9}


def test_resume_with_a_spawned_worker():
    out = topic.resume_with_workers(kind="iterable", workers=1, n=8, batch_size=3, stop_after=1)
    assert out["before + after == uninterrupted"]
    assert set(out["worker snapshots"]) == {"worker_0"}


def test_without_state_rereads():
    out = topic.without_state(n=20, batch_size=4, stop_after=3)
    assert out["ResumableStream: resumed correctly"] and out["PlainStream: resumed correctly"]
    assert out["ResumableStream: items produced by the resumed run"] == 8
    assert out["PlainStream: of which re-read only to be skipped"] == 12
    assert out["plain DataLoader, skipping by hand: reads"] == 20
    assert any("fast-forwarding" in m for m in out["what StatefulDataLoader logged"])


def test_worker_objects_pickle_for_spawn():
    for obj in (
        topic.CountingSquares(3),
        topic.ResumableStream(3),
        topic.EvensFirst(3),
        topic.PlainStream(3),
    ):
        assert pickle.loads(pickle.dumps(obj)) is not None


@pytest.mark.parametrize("kind", list(topic._KINDS))
def test_two_epochs_in_a_row_are_complete(kind):
    # The state hooks must not leak a finished epoch's position into the next one.
    loader = topic._loader(kind, n=9, batch_size=2, workers=0, seed=0)
    epochs = [sorted(v for b in loader for v in b.tolist()) for _ in range(2)]
    assert epochs == [list(range(9))] * 2
