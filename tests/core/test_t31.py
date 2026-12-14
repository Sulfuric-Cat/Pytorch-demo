"""Check that core/31 shows what its comments claim about datasets, samplers and workers."""

from __future__ import annotations

import pickle

import pytest
import torch
from torch.utils.data import DataLoader

from torch_tour.core import t31_data as topic


def test_map_style_contract():
    out = topic.map_style(n=10, batch_size=4)
    assert out["len(dataset)"] == 10 and out["list(dataset) length"] == 10
    assert out["len(loader) = ceil(n / batch_size)"] == 3
    assert out["batch sizes"] == [4, 4, 2]
    assert out["first batch: x shape"] == (4, 1)
    assert out["first batch: y (ints became a tensor)"] == [0, 1, 4, 9]


def test_iterable_dataset_has_no_len_and_no_shuffle():
    out = topic.iterable_style(end=10, batch_size=4)
    assert out["batches"] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert out["len(loader)"].startswith("TypeError")
    assert out["shuffle=True"].startswith("ValueError")
    assert out["worker ids seen with num_workers=0"] == [-1]


def test_dataset_tools():
    out = topic.dataset_tools()
    assert out["ConcatDataset lengths"] == (7, [3, 7])
    assert out["ConcatDataset[3] is Squares(4)[0]"] and out["a + b is a ConcatDataset"]
    assert out["ChainDataset values"] == [0, 1, 2, 100, 101]
    assert out["Subset(indices=[9, 0, 5]) squares"] == [81, 0, 25]
    assert out["random_split([7, 3]) sizes"] == [7, 3]
    assert out["random_split([0.25, 0.25, 0.5]) sizes"] == [3, 2, 5]
    assert out["StackDataset(dict)[1] keys"] == ["features", "squares"]
    # The same generator seed gives the same split.
    assert (
        topic.dataset_tools(seed=0)["random_split([7, 3]) first indices"]
        == out["random_split([7, 3]) first indices"]
    )


def test_batching_options():
    plain = topic.batching(n=10, batch_size=4)
    assert plain["indices per batch"] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    dropped = topic.batching(n=10, batch_size=4, drop_last=True)
    assert (
        dropped["indices per batch"] == [[0, 1, 2, 3], [4, 5, 6, 7]] and dropped["len(loader)"] == 2
    )
    shuffled = topic.batching(n=10, batch_size=4, shuffle=True)
    flat = [i for batch in shuffled["indices per batch"] for i in batch]
    assert sorted(flat) == list(range(10)) and flat != list(range(10))
    assert plain["batch_size=None: first sample x shape"] == (1,)
    assert plain["default_convert(numpy array)"] == "Tensor [0, 1, 2]"
    assert plain["default_collate of two dicts"] == {"a": [1, 3], "b": [[2.0, 4.0], ("x", "y")]}


def test_padding_collate_pads_to_the_batch_maximum():
    out = topic.padding_collate(batch_size=6, max_len=10)
    assert out["default_collate"].startswith("RuntimeError: stack expects")
    tokens, mask, lengths = out["padded tokens"], out["mask"], out["lengths"]
    assert tokens.shape == (6, max(lengths))
    assert mask.sum(dim=1).tolist() == lengths
    assert bool((tokens[~mask] == 0).all()) and bool((tokens[mask] > 0).all())


def test_collate_map_extension_leaves_the_default_alone():
    out = topic.collate_registry()
    assert out["default_collate"].startswith("TypeError")
    assert out["with Point added: point"] == [[0.0, 1.0], [2.0, 3.0]]
    assert out["with Point added: label"] == [0, 1]
    assert out["default map left unchanged"] is True


def test_samplers():
    out = topic.samplers(n=10, batch_size=4)
    assert out["SequentialSampler"] == list(range(10))
    assert sorted(out["RandomSampler"]) == list(range(10))
    assert out["repeated indices with replacement"] > 0
    assert sorted(out["SubsetRandomSampler([0, 2, 4, 6, 8])"]) == [0, 2, 4, 6, 8]
    assert out["BatchSampler(sequential)"] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    # drop_last=True in the batch sampler: two full batches of a permutation.
    batches = out["DataLoader(batch_sampler=...) indices"]
    assert [len(b) for b in batches] == [4, 4] and len({i for b in batches for i in b}) == 8
    assert out["RandomSampler is reshuffled each epoch"] is True


def test_bucketing_reduces_padding_and_keeps_every_index():
    out = topic.bucket_sampler(batch_size=8, pool=4)
    assert out["every index once per epoch"] is True
    assert out["padding fraction, bucketed batches"] < out["padding fraction, shuffled batches"] / 2


def test_weighted_sampler_balances_classes():
    out = topic.weighted_sampler(counts=(900, 90, 10), draws=3000)
    # Without replacement, 3000 draws from 1000 samples are three permutations.
    assert out["drawn by RandomSampler"] == [2700, 270, 30]
    drawn = out["drawn by WeightedRandomSampler"]
    assert sum(drawn) == 3000 and all(800 < d < 1200 for d in drawn)
    distinct, draws = map(int, out["rarest class: distinct samples drawn / draws"].split(" / "))
    assert distinct == 10 and draws > 500


def test_distributed_sampler_partitions_and_pads():
    out = topic.distributed_sampler(n=10, num_replicas=3)
    shares = [out[f"rank {r}"] for r in range(3)]
    assert all(len(s) == 4 for s in shares)
    assert set().union(*map(set, shares)) == set(range(10))
    assert out["repeated to even out"] == 2
    other_epoch = topic.distributed_sampler(n=10, num_replicas=3, epoch=1)
    assert other_epoch["rank 0"] != out["rank 0"]
    fixed = topic.distributed_sampler(n=9, num_replicas=3, shuffle=False)
    assert fixed["rank 1"] == [1, 4, 7]


def test_iterable_dataset_is_duplicated_across_workers_unless_sharded():
    bug = topic.iterable_workers(end=12, num_workers=2, shard=False)
    assert bug["values delivered"] == 24 and bug["distinct values"] == 12
    assert set(bug["worker of each value"]) == {0, 1}
    fixed = topic.iterable_workers(end=12, num_workers=2, shard=True)
    assert fixed["values delivered"] == 12 and fixed["values seen more than once"] == []
    assert sorted(fixed["values in arrival order"]) == list(range(12))
    alone = topic.iterable_workers(end=12, num_workers=0)
    assert alone["values in arrival order"] == list(range(12))


def test_worker_seeding_is_per_worker_and_reproducible():
    out = topic.worker_seeding(num_workers=2, seed=0)
    seeds = out["seeds of the workers (mod 2**32)"]
    assert seeds[1] == (seeds[0] + 1) % 2**32
    assert out["workers' first draws differ"] is True
    assert out["same generator seed: same numbers"] is True
    assert out["other generator seed: other numbers"] is True
    assert {row["worker"] for row in out["rows"]} == {0, 1}


def test_worker_lifecycle():
    out = topic.worker_lifecycle()
    assert out["persistent_workers=True: same processes in epoch 2"] is True
    assert out["persistent_workers=False: same processes in epoch 2"] is False
    assert out["prefetch_factor default with workers"] == 2
    assert out["prefetch_factor with num_workers=0"] is None
    assert out["in_order=True: arrival order"] == list(range(6))
    unordered = out["in_order=False: arrival order"]
    assert sorted(unordered) == list(range(6)) and unordered[0] != 0


def test_timeout_raises():
    out = topic.worker_timeout(timeout=0.1, sample_seconds=0.4)
    assert out["error"] == "DataLoader timed out after 0.1 seconds"


def test_pinned_memory_on_this_machine():
    out = topic.pinned_memory(megabytes=1)
    if torch.accelerator.is_available():
        assert out["batch.is_pinned()"] is True and out["pinned.is_pinned()"] is True
    else:
        assert out["batch.is_pinned()"] is False
        assert "no accelerator" in out["DataLoader warning"]


def test_worker_objects_pickle_for_spawn():
    # What spawn and forkserver send to each worker must survive pickling.
    for obj in (
        topic.CountStream(0, 4),
        topic.Sequences(4),
        topic.WorkerProbe(2),
        topic.SlowSquares(2),
        topic.pad_collate,
        topic.seed_worker,
    ):
        assert pickle.loads(pickle.dumps(obj)) is not None


def test_spawned_worker_loads_the_topic_dataset():
    loader = DataLoader(
        topic.CountStream(0, 4, shard=True),
        batch_size=None,
        num_workers=1,
        multiprocessing_context="spawn",
    )
    assert [int(item["value"]) for item in loader] == [0, 1, 2, 3]


@pytest.mark.parametrize("workers", [0, 1])
def test_throughput_reports_every_setting(workers):
    out = topic.throughput(items=16, delay=0.0, max_workers=workers, batch_size=8)
    assert [r["num_workers"] for r in out["rows"]] == list(range(workers + 1))
    assert all(r["batches per second"] > 0 for r in out["rows"])
