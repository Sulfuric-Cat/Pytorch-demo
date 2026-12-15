"""Check that core/47 shows what its comments claim.

RPC workers take seconds to start, so each test starts them once. Without
torch.distributed.rpc (Windows builds) the demos raise Unavailable.
"""

from __future__ import annotations

import pytest

from torch_tour.core import t47_rpc as topic
from torch_tour.env import Unavailable, missing
from torch_tour.viz import distributed

pytestmark = pytest.mark.timeout(600)


def run(fn, **kwargs):
    try:
        result = fn(**kwargs)
        return list(result) if fn.__demo__.streaming else result
    except Unavailable as err:
        pytest.skip(f"unavailable here: {err}")


def test_without_rpc_the_demos_are_unavailable_not_broken():
    if missing("rpc") is None:
        pytest.skip("rpc is available here")
    with pytest.raises(Unavailable):
        topic.rpc_calls()


def test_calls_and_rrefs_behave_as_documented():
    out = run(topic.rpc_calls)
    calls = {row["call"]: row["result"] for row in out["calls"]}
    assert out["get_worker_info('worker1')"] == "name=worker1, id=1"
    assert out["options"]["init_method"].startswith("tcp://127.0.0.1:")
    assert calls["rpc_sync('worker1', add, (ones(2), 3))"].tolist() == [4.0, 4.0]
    assert calls["rpc_sync('worker1', whoami)"] == "worker1"
    assert calls["torch.futures.wait_all(three rpc_async)"] == [0.5, 1.5, 2.5]
    assert calls["rref.owner(), owner_name()"] == "worker1, worker1"
    assert calls["rref.is_owner() on worker0"] is False
    # The counter started at 10 and every proxy call changed the same object.
    assert calls["rref.rpc_sync().increment(1)"] == 11
    assert calls["rref.rpc_async().increment(2).wait()"] == 13
    assert calls["rref.remote().increment(3).to_here()"] == 16
    assert calls["rref.to_here().value (a copy)"] == 16
    assert calls["rpc_sync(owner, read_owned_counter, (rref,))"] == [True, 16]
    assert "localValue() on user" in calls["rref.local_value() on a user"]
    assert calls["rpc.RRef(Counter(5)).is_owner()"] is True
    # (1 + 1) * 10, computed across both workers.
    assert calls["rpc_sync('worker1', add_then_scale, ('worker0', 1.0))"] == 20.0
    text = distributed.rpc_sequence(out["sequence"])
    assert text.startswith("sequenceDiagram") and "Note over worker0" in text


def test_remote_errors_come_back_and_timeouts_stop_waiting():
    out = run(topic.rpc_errors, sleep=0.6, timeout=0.2)
    assert out["remote exception type"] == "ValueError"
    assert "negative input -1" in " ".join(out["first lines of the message"])
    assert out["rpc_async: raised at wait()"] is True
    assert "timeout" in out["rpc_sync(timeout=0.2)"]
    assert out["rpc_sync without timeout (uses rpc_timeout)"] == 0.05


def test_parameter_server_equals_full_batch_sgd():
    records = run(topic.parameter_server, trainers=2, steps=5)
    summary = records[-1]
    steps = [r for r in records if r["kind"] == "step"]
    assert {r["rank"] for r in steps} == {1, 2} and len(steps) == 10
    assert summary["max difference to one-process SGD"] < 1e-5
    assert summary["reference losses"][-1] < summary["reference losses"][0]


def test_distributed_autograd_matches_one_process_and_leaves_grad_empty():
    out = run(topic.distributed_autograd, steps=4)
    assert out["max loss difference to one process"] < 1e-5
    assert out["body.weight.grad"] == "None"
    assert sorted(out["gradients held in the context on worker 0"]) == [(4,), (4, 3)]
    assert out["RRef.backward: gradients on worker 0"] == 2
