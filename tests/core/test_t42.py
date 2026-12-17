"""Check core/42: sharing really shares, workers are spawn-safe, and nothing is left
running or changed. The tests that start processes use the smallest settings."""

from __future__ import annotations

import inspect
import multiprocessing
import os
import subprocess
import sys

import torch
import torch.multiprocessing as mp

from torch_tour.core import t42_multiprocessing as topic


def test_strategy_is_restored():
    before = mp.get_sharing_strategy()
    out = topic.sharing_strategies()
    assert out["after set_sharing_strategy('file_system')"] == "file_system"
    assert out["restored"] == before == mp.get_sharing_strategy()
    assert "file_system" in out["get_all_sharing_strategies()"]
    assert "spawn" in out["start methods here"]


def test_share_memory_is_in_place():
    out = topic.shared_memory_tensor()
    assert out["is_shared() before"] is False
    assert out["is_shared() after share_memory_()"] is True
    assert out["share_memory_() returns the same tensor"] is True
    assert out["a view made earlier is shared too"] is True
    assert out["(t * 2).is_shared()"] is False and out["t.clone().is_shared()"] is False
    assert out["parameters shared after model.share_memory()"] is True


def test_workers_are_importable_top_level_functions():
    # spawn pickles a worker by module and qualified name; a nested function would fail.
    for worker in (topic._increment_worker, topic._fill_worker, topic._hogwild_worker):
        assert worker.__qualname__ == worker.__name__
        assert getattr(topic, worker.__name__) is worker
    # Every process start in the module goes through the spawn context.
    source = inspect.getsource(topic)
    assert 'get_context("fork")' not in source and "mp.set_start_method(" not in source
    assert source.count('mp.get_context("spawn")') >= 3
    rows = {row["method"]: row for row in topic.start_methods()}
    assert rows["spawn"]["available here"] is True
    assert rows["spawn"]["context type"] == "SpawnContext"  # the stdlib context class


def test_child_writes_into_the_parents_tensor():
    out = topic.shared_between_processes(n=4)
    assert out["is_shared() before put"] is False and out["is_shared() after put"] is True
    assert out["child pid"] != out["parent pid"] == os.getpid()
    assert out["tensor as the parent sees it now"] == [1.0, 1.0, 1.0, 1.0]
    assert out["sum the child computed after += 1"] == 4.0
    assert out["child exit code"] == 0
    assert not multiprocessing.active_children()


def test_spawn_fills_the_shared_result_and_forwards_errors():
    threads = torch.get_num_threads()
    out = topic.spawn_and_join(nprocs=2, show_error=True)
    assert out["filled by spawn(join=True)"] == [10.0, 20.0]
    assert out["filled by start_processes(join=False)"] == [10.0, 20.0]
    assert out["context type"] == "ProcessContext" and out["is a ProcessContext"] is True
    assert out["error from a failing worker"].startswith("ProcessRaisedException")
    assert "worker 0 was asked to fail" in out["error from a failing worker"]
    assert out["the message includes the child traceback"] is True
    # set_num_threads(1) ran in the workers, not here.
    assert torch.get_num_threads() == threads
    assert not multiprocessing.active_children()


def test_hogwild_trains_the_parents_model():
    records = list(topic.hogwild_training(processes=2, steps=20))
    summary = records[-1]
    workers = [r for r in records if r["process"] >= 0]
    assert {r["process"] for r in workers} == {0, 1}
    assert len(workers) == 2 * 20
    for rank in (0, 1):
        assert [r["step"] for r in workers if r["process"] == rank] == list(range(1, 21))
    # The parent never ran an optimizer, yet its loss fell: the weights are shared.
    assert summary["process"] == -1 and summary["parameters shared"] is True
    assert summary["parent loss after"] < summary["parent loss before"]
    assert not multiprocessing.active_children()


def test_hogwild_cleans_up_when_abandoned():
    steps = topic.hogwild_training(processes=1, steps=50)
    next(steps)
    steps.close()  # runs the generator's finally block
    assert not multiprocessing.active_children()


def test_pitfalls_use_this_machines_numbers():
    rows = {row["pitfall"]: row for row in topic.multiprocessing_pitfalls(processes=3)}
    expected = 3 * torch.get_num_threads()
    assert f"= {expected} threads on {os.cpu_count()} cores" in rows["oversubscription"]["here"]


def test_future_chain():
    out = topic.future_basics(value=1.5, delay=0.01)
    assert out["done() before set_result"] is False and out["done() after set_result"] is True
    assert out["wait()"] == out["value()"] == 1.5
    assert out["then(lambda f: f.wait() + 1).wait()"] == 2.5
    assert out["add_done_callback saw"] == [1.5]
    assert out["value set by another thread"] == [1.0, 1.0]
    assert out["wait() on a failed future raises"] == "ValueError: the computation failed"


def test_future_groups():
    out = topic.future_groups(count=4)
    assert out["combined.done() after each set_result"] == [False, False, False, True]
    assert out["wait_all(futures)"] == [0, 10, 20, 30]
    assert out["sum chained with then()"] == 60
    assert out["collect_all(...).wait() returns"] == "Future"
    if sys.platform == "win32":
        assert out["wait_all with a failed future"].startswith("skipped on Windows")
    else:
        assert out["wait_all with a failed future"].startswith("RuntimeError")


def test_wait_all_with_a_failure_in_a_fresh_process():
    # Run in a child process: on Windows the call ends the process, and the
    # demo skips it there. This test keeps that claim checked.
    code = (
        "from torch_tour.core import t42_multiprocessing as t; "
        "print(t._wait_all_with_a_failure(), flush=True)"
    )
    child = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    if sys.platform == "win32":
        assert child.returncode != 0, child.stdout
    else:
        assert child.returncode == 0, child.stderr
        assert child.stdout.strip() == "RuntimeError: one of them failed"
