"""Check that torchdata/01 shows what it claims about torchdata.nodes pipelines."""

from __future__ import annotations

import pickle

import pytest

pytest.importorskip("torchdata")

from torch_tour.ecosystem.torchdata import t01_nodes as topic


def test_first_pipeline_and_drop_last():
    out = topic.first_pipeline(n=10, batch_size=3, drop_last=False)
    assert out["epoch 1"] == [[0, 1, 4], [9, 16, 25], [36, 49, 64], [81]]
    assert out["epoch 2 (the Loader resets the chain)"] == out["epoch 1"]
    assert out["Unbatcher(Batcher(...)) gives back"] == list(range(10))
    assert out["type(Mapper(...))"] == "ParallelMapper"
    dropped = topic.first_pipeline(n=10, batch_size=3, drop_last=True)
    assert dropped["epoch 1"][-1] == [36, 49, 64]


def test_map_style_sources_cover_each_item_once():
    out = topic.map_style_sources(n=5, seed=1, epochs=3)
    assert out["every item once per epoch"]
    assert all(sorted(e) == list(range(5)) for e in out["SamplerWrapper yields indices"])


def test_custom_node_filters_and_resumes():
    out = topic.custom_node(n=20, divisor=3)
    assert out["first two"] == [0, 3]
    assert out["rest"] == [6, 9, 12, 15, 18]
    assert out["resume gives exactly the rest"]


def test_parallel_threads_keep_order_when_asked():
    ordered = topic.parallel_threads(workers=4, items=12, delay=0.005, in_order=True)
    assert ordered["order received"] == list(range(12))
    unordered = topic.parallel_threads(workers=4, items=12, delay=0.005, in_order=False)
    assert sorted(unordered["order received"]) == list(range(12))
    assert ordered["threads used"] <= 4


def test_prefetch_and_pin_guarded():
    out = topic.prefetch_and_pin(items=4)
    assert out["Prefetcher output"] == [0, 1, 2, 3]
    assert "PinMemory" in out or "PinMemory: is_pinned()" in out


@pytest.mark.parametrize(
    ("stop", "per_source"),
    [
        ("ALL_DATASETS_EXHAUSTED", {"a": 100, "b": 20, "c": 50}),
    ],
)
def test_all_datasets_exhausted_sees_each_item_once(stop, per_source):
    out = topic.weighted_mixing(stop=stop)
    assert out["items per source"] == per_source


def test_first_dataset_exhausted_stops_early():
    out = topic.weighted_mixing(stop="FIRST_DATASET_EXHAUSTED")
    assert out["items drawn"] < 170
    assert topic.weighted_mixing(stop="CYCLE_FOREVER")["items drawn"] == 300


def test_checkpoint_resume_is_exact():
    out = topic.checkpoint_resume(n=24, batch_size=4, stop_after=2, seed=3)
    assert out["before + after == uninterrupted"]
    assert len(out["before the checkpoint"]) == 2
    assert out["isinstance(CountTo(10), Stateful)"]
    assert out["IterableWrapper(CountTo) state"]["root"]["iterable"] == {"start": 4}


def test_migration_matches_dataloader():
    out = topic.migration(n=10, batch_size=3, seed=2)
    assert out["identical"]


def test_process_mode_objects_pickle():
    import functools

    for obj in (
        topic.square,
        topic.SlowSquares(3),
        topic.CountTo(3),
        functools.partial(topic.timed_work, delay=0.0, t0=0.0),
    ):
        assert pickle.loads(pickle.dumps(obj)) is not None


def test_process_workers_do_not_outlive_the_demo():
    psutil = pytest.importorskip("psutil")

    def workers() -> list[int]:
        # The resource tracker is multiprocessing's own helper, not a demo worker.
        return [
            p.pid
            for p in psutil.Process().children(recursive=True)
            if "resource_tracker" not in " ".join(p.cmdline())
        ]

    before = set(workers())
    topic.parallel_processes(workers=1, items=4)
    assert set(workers()) - before == set()
