"""core/43 · Distributed basics on gloo.

torch.distributed is message passing between processes: every process (a
"rank") runs the same script and they exchange tensors through collectives.
DistributedDataParallel, FSDP and DTensor are all built from the dozen
primitives shown here, so knowing what each one does to each rank's tensor
makes the higher layers readable. Everything runs on local CPU processes with
the gloo backend, the one backend that exists on every platform.

Docs: https://docs.pytorch.org/docs/2.15/distributed.html
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from torch_tour import parallel
from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/43",
    title="Distributed basics on gloo",
    summary=(
        "Backends, process-group initialization, every collective and point-to-point "
        "call with the tensors each rank holds before and after, sub-groups, object "
        "collectives, the key-value stores and the debugging aids, on CPU processes."
    ),
    apis=(
        Api("torch.distributed.is_available"),
        Api("torch.distributed.is_gloo_available"),
        Api("torch.distributed.is_nccl_available"),
        Api("torch.distributed.is_mpi_available"),
        Api("torch.distributed.distributed_c10d.is_ucc_available"),
        Api("torch.distributed.distributed_c10d.is_xccl_available"),
        Api("torch.distributed.distributed_c10d.is_backend_available"),
        Api("torch.distributed.Backend"),
        Api("torch.distributed.get_backend"),
        Api("torch.distributed.get_backend_config"),
        Api("torch.distributed.get_default_backend_for_device"),
        Api("torch.distributed.init_process_group"),
        Api("torch.distributed.is_initialized"),
        Api("torch.distributed.get_rank"),
        Api("torch.distributed.get_world_size"),
        Api("torch.distributed.get_pg_count"),
        Api("torch.distributed.get_node_local_rank"),
        Api("torch.distributed.set_timeout"),
        Api("torch.distributed.distributed_c10d.destroy_process_group"),
        Api("torch.distributed.broadcast"),
        Api("torch.distributed.all_reduce"),
        Api("torch.distributed.ReduceOp"),
        Api("torch.distributed.reduce"),
        Api("torch.distributed.all_gather"),
        Api("torch.distributed.all_gather_into_tensor"),
        Api("torch.distributed.all_gather_single"),
        Api("torch.distributed.gather"),
        Api("torch.distributed.gather_single"),
        Api("torch.distributed.scatter"),
        Api("torch.distributed.reduce_scatter"),
        Api("torch.distributed.reduce_scatter_single"),
        Api("torch.distributed.all_to_all"),
        Api("torch.distributed.all_to_all_single"),
        Api("torch.distributed.barrier"),
        Api("torch.distributed.monitored_barrier"),
        Api("torch.distributed.send"),
        Api("torch.distributed.recv"),
        Api("torch.distributed.isend"),
        Api("torch.distributed.irecv"),
        Api("torch.distributed.batch_isend_irecv"),
        Api("torch.distributed.P2POp"),
        Api("torch.distributed.send_object_list"),
        Api("torch.distributed.recv_object_list"),
        Api("torch.distributed.Work"),
        Api("torch.distributed.Work.wait"),
        Api("torch.distributed.Work.is_completed"),
        Api("torch.distributed.Work.get_future"),
        Api("torch.distributed.new_group"),
        Api("torch.distributed.split_group", stability="experimental"),
        Api("torch.distributed.get_group_rank"),
        Api("torch.distributed.get_global_rank"),
        Api("torch.distributed.get_process_group_ranks"),
        Api("torch.distributed.broadcast_object_list"),
        Api("torch.distributed.all_gather_object"),
        Api("torch.distributed.gather_object"),
        Api("torch.distributed.scatter_object_list"),
        Api("torch.distributed.Store"),
        Api("torch.distributed.TCPStore"),
        Api("torch.distributed.FileStore"),
        Api("torch.distributed.HashStore"),
        Api("torch.distributed.PrefixStore"),
        Api("torch.distributed.Store.set"),
        Api("torch.distributed.Store.get"),
        Api("torch.distributed.Store.add"),
        Api("torch.distributed.Store.wait"),
        Api("torch.distributed.Store.compare_set"),
        Api("torch.distributed.Store.check"),
        Api("torch.distributed.Store.delete_key"),
        Api("torch.distributed.Store.num_keys"),
        Api("torch.distributed.Store.append"),
        Api("torch.distributed.Store.multi_set"),
        Api("torch.distributed.Store.multi_get"),
        Api("torch.distributed.Store.set_timeout"),
        Api("torch.distributed.DistStoreError"),
        Api("torch.distributed.get_debug_level"),
        Api("torch.distributed.set_debug_level_from_env"),
        Api("torch.distributed.distributed_c10d.record_comm"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/distributed.html",
        "https://docs.pytorch.org/tutorials/beginner/dist_overview.html",
        "https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html",
    ),
)

# Upper bound for one launch. It only matters when something is broken: a
# healthy launch of two workers takes one to two seconds, mostly importing torch.
_TIMEOUT = 90.0
# TCPStore defaults to a libuv-based server, which torch's Windows build does
# not include ("use_libuv was requested but PyTorch was built without libuv
# support"). The store init_process_group makes works there; one built
# directly needs use_libuv=False.
_LIBUV = sys.platform != "win32"


def _attempt(call: Any) -> Any:
    """Run one experiment in a worker and turn an exception into text.

    An unsupported collective raises before anything is sent, on every rank
    alike, so the ranks stay in step and the next experiment can still run.
    """
    try:
        return call()
    except Exception as err:
        return f"{type(err).__name__}: {str(err).strip().splitlines()[0][:200]}"


def _by_rank(per_rank: list[dict[str, Any]], label: str = "call") -> list[dict[str, Any]]:
    """Turn one dict per rank into one row per key with a column per rank,
    which reads better than a wide table with one row per rank."""
    keys = list(dict.fromkeys(key for result in per_rank for key in result))
    return [
        {label: key, **{f"rank {r}": res.get(key, "") for r, res in enumerate(per_rank)}}
        for key in keys
    ]


def _failed(value: Any) -> bool:
    return isinstance(value, str) and "Error" in value.split(":")[0]


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


@demo("Which backends does this build have?")
def backends() -> list[dict[str, Any]]:
    """Availability of each communication backend in this build, with the reason."""
    # NCCL is NVIDIA's library: it is compiled only into CUDA builds for Linux.
    if sys.platform == "win32":
        nccl_why = "NCCL is not built for Windows; gloo is the backend there."
    elif not torch.backends.cuda.is_built():
        nccl_why = "This is a CPU-only build of torch; NCCL ships with CUDA builds for Linux."
    else:
        nccl_why = "Used for CUDA tensors."
    rows = [
        ("torch.distributed", dist.is_available(), "The package itself (USE_DISTRIBUTED=1)."),
        ("gloo", dist.is_gloo_available(), "TCP sockets, CPU tensors, every platform."),
        ("nccl", dist.is_nccl_available(), nccl_why),
        ("mpi", dist.is_mpi_available(), "Only when torch is built from source against MPI."),
        ("ucc", dist.is_ucc_available(), "Experimental; needs a build with UCC."),
        ("xccl", dist.is_xccl_available(), "Intel GPUs (XPU builds)."),
    ]
    table = [{"backend": name, "available": ok, "note": note} for name, ok, note in rows]
    # Backend is an enum of lowercase strings; calling it validates a name, so a
    # typo fails here instead of deep inside init_process_group.
    table.append(
        {
            "backend": "Backend('GLOO')",
            "available": dist.is_backend_available(dist.Backend("GLOO")),
            "note": f"parses to {dist.Backend('GLOO')!r}; Backend.NCCL is {dist.Backend.NCCL!r}",
        }
    )
    table.append(
        {
            "backend": "default for device 'cpu'",
            "available": True,
            "note": dist.get_default_backend_for_device("cpu"),
        }
    )
    return table


# ---------------------------------------------------------------------------
# Initialization and shutdown
# ---------------------------------------------------------------------------


def initialization_worker(
    rank: int, world_size: int, method: str, port: int, path: str
) -> dict[str, Any]:
    """Join the default group in one of the four documented ways, then leave it."""
    facts: dict[str, Any] = {"is_initialized() before": dist.is_initialized()}
    limit = timedelta(seconds=60)
    if method == "tcp":
        # Rank 0 opens a TCPStore on this address; the others connect to it.
        url = f"tcp://127.0.0.1:{port}"
        dist.init_process_group(
            "gloo", init_method=url, rank=rank, world_size=world_size, timeout=limit
        )
    elif method == "file":
        # A file every process can see and lock. It must not exist beforehand:
        # a stale file from an earlier run makes the new group read old addresses.
        url = Path(path).as_uri()
        dist.init_process_group(
            dist.Backend.GLOO, init_method=url, rank=rank, world_size=world_size, timeout=limit
        )
    elif method == "env":
        # The default, "env://": this is what torchrun sets for every worker.
        os.environ.update(
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port),
            RANK=str(rank),
            WORLD_SIZE=str(world_size),
        )
        dist.init_process_group("gloo", timeout=limit)
    else:
        # An explicit store: the caller owns the rendezvous. `store` and
        # `init_method` are mutually exclusive.
        store = dist.TCPStore("127.0.0.1", port, world_size, rank == 0, limit, use_libuv=_LIBUV)
        dist.init_process_group(
            "gloo", store=store, rank=rank, world_size=world_size, timeout=limit
        )
    facts["is_initialized() after init"] = dist.is_initialized()
    facts["get_rank()"] = dist.get_rank()
    facts["get_world_size()"] = dist.get_world_size()
    facts["get_backend()"] = dist.get_backend()
    facts["get_backend_config()"] = dist.get_backend_config()
    facts["get_pg_count()"] = dist.get_pg_count()
    # LOCAL_RANK is set by torchrun; other launchers need the fallback.
    facts["get_node_local_rank(fallback_rank=rank)"] = dist.get_node_local_rank(fallback_rank=rank)
    # The timeout given at init can be changed later, for all future operations.
    dist.set_timeout(timedelta(seconds=30))
    ones = torch.ones(1)
    dist.all_reduce(ones)
    facts["all_reduce(ones(1))"] = ones.item()
    dist.destroy_process_group()
    facts["is_initialized() after destroy"] = dist.is_initialized()
    facts["get_rank() after destroy"] = _attempt(dist.get_rank)
    return facts


@demo("init_process_group: tcp, file, env and store", slow=True, fast={"world_size": 2})
def initialization(method: str = "tcp", world_size: int = 2) -> list[dict[str, Any]]:
    """Form the default process group with the chosen rendezvous `method`.

    All four end in the same state. They differ in how a process learns where
    the others are: a TCP address of rank 0, a shared file, environment
    variables, or a store object you built yourself.
    """
    if method not in ("tcp", "file", "env", "store"):
        raise ValueError("method must be one of: tcp, file, env, store")
    with tempfile.TemporaryDirectory() as tmp:
        # backend=None: the launcher only starts the processes, the worker
        # initializes the group itself because that is the subject here.
        # A free port is found at launch time; a fixed one (the docs use 23456
        # and 29500) collides when two runs overlap.
        results = parallel.launch(
            initialization_worker,
            world_size,
            (method, parallel.free_port(), str(Path(tmp) / "rendezvous")),
            backend=None,
            timeout=_TIMEOUT,
        )
    return _by_rank(results)


# ---------------------------------------------------------------------------
# Collectives
# ---------------------------------------------------------------------------


def collectives_worker(rank: int, world_size: int, length: int) -> dict[str, Any]:
    """Every collective once. Returns name -> (tensor before, tensor after)."""
    last = world_size - 1
    # Each rank's data starts at 10 * rank, so the origin of a value stays visible.
    mine = torch.arange(length, dtype=torch.float32) + 10 * rank
    chunks = [torch.arange(2, dtype=torch.float32) + 10 * r + rank for r in range(world_size)]
    out: dict[str, Any] = {}

    def broadcast():
        x = mine.clone()
        dist.broadcast(x, src=last)
        return mine, x

    def all_reduce():
        x = mine.clone()
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        return mine, x

    def reduce():
        x = mine.clone()
        dist.reduce(x, dst=0, op=dist.ReduceOp.SUM)
        # Only dst holds the result. gloo uses the other ranks' tensors as
        # scratch space, so their content afterwards is not meaningful.
        return mine, x if rank == 0 else None

    def all_gather():
        slots = [torch.zeros(length) for _ in range(world_size)]
        dist.all_gather(slots, mine)
        return mine, torch.cat(slots)

    def all_gather_into_tensor():
        # One preallocated output instead of a list: no per-rank allocations.
        # gloo wants the concatenated (1-D) layout, not a stacked one.
        output = torch.zeros(world_size * length)
        dist.all_gather_into_tensor(output, mine)
        return mine, output

    def all_gather_single():
        # The name the 2.15 docs use for the same operation.
        output = torch.zeros(world_size * length)
        dist.all_gather_single(output, mine)
        return mine, output

    def gather():
        slots = [torch.zeros(length) for _ in range(world_size)] if rank == 0 else None
        dist.gather(mine, slots, dst=0)
        return mine, torch.cat(slots) if slots is not None else None

    def gather_single():
        output = torch.zeros(world_size * length) if rank == 0 else None
        dist.gather_single(mine, output, dst=0)
        return mine, output

    def scatter():
        pieces = [mine + 100 * r for r in range(world_size)] if rank == 0 else None
        received = torch.zeros(length)
        dist.scatter(received, pieces, src=0)
        return torch.cat(pieces) if pieces is not None else None, received

    def reduce_scatter():
        # Rank r receives the sum, over all ranks, of chunk r of their lists.
        received = torch.zeros(2)
        dist.reduce_scatter(received, chunks, op=dist.ReduceOp.SUM)
        return torch.cat(chunks), received

    def reduce_scatter_single():
        received = torch.zeros(2)
        dist.reduce_scatter_single(received, torch.cat(chunks))
        return torch.cat(chunks), received

    def all_to_all():
        # Chunk r of my list goes to rank r; I receive chunk `rank` of everyone's.
        received = [torch.zeros(2) for _ in range(world_size)]
        dist.all_to_all(received, chunks)
        return torch.cat(chunks), torch.cat(received)

    def all_to_all_single():
        received = torch.zeros(2 * world_size)
        dist.all_to_all_single(received, torch.cat(chunks))
        return torch.cat(chunks), received

    experiments = (
        broadcast,
        all_reduce,
        reduce,
        all_gather,
        all_gather_into_tensor,
        all_gather_single,
        gather,
        gather_single,
        scatter,
        reduce_scatter,
        reduce_scatter_single,
        all_to_all,
        all_to_all_single,
    )
    for experiment in experiments:
        out[experiment.__name__] = _attempt(experiment)
    # barrier exchanges no data: it returns once every rank has reached it.
    out["barrier"] = _attempt(lambda: dist.barrier(timeout=timedelta(seconds=30)))
    return out


COLLECTIVE_NOTES = {
    "broadcast": "src (the last rank) overwrites everyone's tensor",
    "all_reduce": "every rank ends with the elementwise sum",
    "reduce": "only dst (rank 0) holds the sum",
    "all_gather": "every rank gets every rank's tensor, as a list",
    "all_gather_into_tensor": "the same, into one preallocated tensor",
    "all_gather_single": "2.15 docs name for all_gather_into_tensor",
    "gather": "only dst (rank 0) gets everyone's tensor",
    "gather_single": "gather into one preallocated tensor",
    "scatter": "src (rank 0) hands a different piece to each rank",
    "reduce_scatter": "rank r gets the sum of everyone's chunk r",
    "reduce_scatter_single": "the same, from one tensor instead of a list",
    "all_to_all": "chunk r of each rank's list travels to rank r",
    "all_to_all_single": "the same, from one tensor instead of a list",
    "barrier": "no data; returns when every rank has arrived",
}


@demo("Collectives: what each rank holds before and after", slow=True, fast={"world_size": 2})
def collectives(world_size: int = 2, length: int = 3) -> dict[str, Any]:
    """Run every collective on `world_size` processes and return, per operation,
    each rank's tensor before and after. Operations gloo lacks are listed with
    the error they raise."""
    per_rank = parallel.launch(collectives_worker, world_size, (length,), timeout=_TIMEOUT)
    operations: dict[str, Any] = {}
    unsupported: dict[str, str] = {}
    for name, note in COLLECTIVE_NOTES.items():
        outcomes = [result[name] for result in per_rank]
        if _failed(outcomes[0]):
            unsupported[name] = outcomes[0]
        elif name == "barrier":
            operations[name] = {"note": note, "before": [], "after": []}
        else:
            # None marks a rank that contributes or receives nothing in this call.
            operations[name] = {
                "note": note,
                "before": [pair[0] for pair in outcomes],
                "after": [pair[1] for pair in outcomes],
            }
    return {"world_size": world_size, "operations": operations, "unsupported": unsupported}


def reduce_ops_worker(rank: int, world_size: int) -> dict[str, Any]:
    """all_reduce with every ReduceOp; integer data so the bitwise ones apply."""
    out: dict[str, Any] = {}
    mine = torch.tensor([1, 2, 3, 12]) + 4 * rank
    out["input"] = mine.tolist()
    for name in ("SUM", "AVG", "PRODUCT", "MIN", "MAX", "BAND", "BOR", "BXOR"):

        def run(name: str = name) -> list[float]:
            # AVG divides, so it needs a floating dtype; the bitwise ops need integers.
            x = mine.clone().float() if name == "AVG" else mine.clone()
            dist.all_reduce(x, op=getattr(dist.ReduceOp, name))
            return x.tolist()

        out[name] = _attempt(run)

    def premul_sum() -> list[float]:
        # PREMUL_SUM(factor) scales locally before summing. NCCL and XCCL only.
        x = mine.clone().float()
        dist.all_reduce(x, op=dist.ReduceOp.PREMUL_SUM(0.5))
        return x.tolist()

    out["PREMUL_SUM(0.5)"] = _attempt(premul_sum)

    def complex_sum() -> str:
        x = torch.tensor([1 + 1j]) * (rank + 1)
        dist.all_reduce(x)
        return str(x.tolist())

    out["SUM on complex64"] = _attempt(complex_sum)
    return out


@demo("all_reduce with every ReduceOp", slow=True, fast={"world_size": 2})
def reduce_ops(world_size: int = 2) -> list[dict[str, Any]]:
    """The result of `all_reduce` for each reduction, next to each rank's input."""
    per_rank = parallel.launch(reduce_ops_worker, world_size, timeout=_TIMEOUT)
    inputs = "; ".join(f"rank {r}: {result['input']}" for r, result in enumerate(per_rank))
    rows = []
    for name in per_rank[0]:
        if name == "input":
            continue
        value = per_rank[0][name]
        # After all_reduce every rank holds the same tensor; that is the point
        # of the call, and the test file checks it.
        same = all(result[name] == value for result in per_rank)
        rows.append(
            {
                "op": name,
                "inputs": inputs if not name.endswith("complex64") else "rank r: [(r+1)(1+1j)]",
                "result on every rank": str(value),
                "supported by gloo": not _failed(value),
                "identical on all ranks": same,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Point-to-point and async handles
# ---------------------------------------------------------------------------


def point_to_point_worker(rank: int, world_size: int) -> dict[str, Any]:
    """Blocking and non-blocking messages between two specific ranks."""
    out: dict[str, Any] = {}
    right, left = (rank + 1) % world_size, (rank - 1) % world_size

    # --- send / recv: blocking, between rank 0 and rank 1 ---
    if rank == 0:
        dist.send(torch.arange(3.0), dst=1, tag=7)
        out["send / recv (tag=7)"] = "sent [0.0, 1.0, 2.0] to rank 1"
    elif rank == 1:
        buffer = torch.zeros(3)
        # recv fills a preallocated tensor: shape and dtype must match the
        # sender's, nothing checks that for you. It returns the sender's rank.
        sender = dist.recv(buffer, src=0, tag=7)
        out["send / recv (tag=7)"] = f"received {buffer.tolist()} from rank {sender}"

    # --- isend / irecv: every rank passes a tensor to its right neighbour ---
    # With blocking send in a ring, every rank would wait for its neighbour to
    # receive while that neighbour is itself stuck in send: a deadlock. The
    # non-blocking calls return a Work handle at once.
    outgoing = torch.full((2,), float(rank))
    incoming = torch.zeros(2)
    send_work = dist.isend(outgoing, dst=right)
    recv_work = dist.irecv(incoming, src=left)
    send_work.wait()
    recv_work.wait()
    out["isend/irecv ring: received"] = f"{incoming.tolist()} from rank {left}"
    out["handle type"] = type(recv_work).__name__
    out["is_completed() after wait()"] = recv_work.is_completed()

    # --- batch_isend_irecv: the same ring as one batch of P2POp ---
    outgoing = torch.full((2,), 100.0 + rank)
    incoming = torch.zeros(2)
    ops = [dist.P2POp(dist.isend, outgoing, right), dist.P2POp(dist.irecv, incoming, left)]
    for work in dist.batch_isend_irecv(ops):
        work.wait()
    out["batch_isend_irecv: received"] = incoming.tolist()

    # --- Python objects instead of tensors (pickled, so only for small metadata) ---
    if rank == 0:
        dist.send_object_list(["config", 12, {"lr": 0.1}], dst=1)
        out["send_object_list / recv_object_list"] = "sent 3 objects to rank 1"
    elif rank == 1:
        objects: list[Any] = [None, None, None]
        dist.recv_object_list(objects, src=0)
        out["send_object_list / recv_object_list"] = f"received {objects}"

    # --- async_op=True on a collective returns the same kind of handle ---
    x = torch.arange(4.0) + rank
    work = dist.all_reduce(x, async_op=True)
    # wait() blocks until the result is in `x`; reading x before that is a race.
    work.wait()
    out["all_reduce(async_op=True)"] = f"{type(work).__name__}, result {x.tolist()}"
    y = torch.arange(4.0) + rank
    future = dist.all_reduce(y, async_op=True).get_future()
    future.wait()
    out["get_future()"] = f"{type(future).__module__}.{type(future).__name__}, done={future.done()}"

    return out


def send_to_self_worker(rank: int, world_size: int) -> str:
    """Try an isend to this worker's own rank."""
    dist.isend(torch.ones(1), dst=rank).wait()
    return "worked"


@demo("Point-to-point messages and async handles", slow=True, fast={"world_size": 2})
def point_to_point(world_size: int = 2) -> list[dict[str, Any]]:
    """send/recv, isend/irecv in a ring, batched P2P, object lists, and the
    `Work` handle that `async_op=True` returns."""
    # The launcher's timeout matters most here: a recv whose matching send never
    # happens blocks forever, and only the parent can end that.
    per_rank = parallel.launch(point_to_point_worker, world_size, timeout=_TIMEOUT)
    rows = _by_rank(per_rank, label="experiment")
    # Sending to yourself is not something gloo supports. It runs in its own
    # one-rank job because the failure is platform dependent: an error on
    # Linux, and on Windows the worker process may crash outright.
    try:
        outcome = str(parallel.launch(send_to_self_worker, 1, timeout=_TIMEOUT)[0])
    except parallel.WorkerError as err:
        outcome = _first_error_line(str(err))
    rows.append({"experiment": "isend(dst=own rank), alone in a 1-rank job", "rank 0": outcome})
    return rows


def _first_error_line(report: str) -> str:
    """The most telling line of a WorkerError: the exception, or the exit code."""
    lines = [line.strip() for line in report.splitlines() if line.strip()]
    for line in reversed(lines):
        if "Error" in line.split(":")[0] or line.startswith("exited with code"):
            return line[:200]
    return lines[-1][:200] if lines else report


# ---------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------


def groups_worker(rank: int, world_size: int) -> dict[str, Any]:
    """A sub-group of the first and last rank, and what its members see."""
    members = sorted({0, world_size - 1})
    # Every rank of the world must call new_group, members or not, and in the
    # same order: the call itself is a collective that hands out a group id.
    group = dist.new_group(members)
    out: dict[str, Any] = {"member": rank in members}
    # Non-members get a sentinel (GroupMember.NON_GROUP_MEMBER) instead of a handle.
    out["new_group returns"] = type(group).__name__ if rank in members else repr(group)
    out["get_rank(group)"] = dist.get_rank(group)
    out["get_world_size(group)"] = dist.get_world_size(group)
    out["get_process_group_ranks(group)"] = dist.get_process_group_ranks(group)
    last = world_size - 1
    out[f"get_group_rank(group, {last})"] = dist.get_group_rank(group, last)
    out["get_global_rank(group, 0)"] = dist.get_global_rank(group, 0)
    x = torch.ones(2) * (rank + 1)
    if rank in members:
        # Only members communicate; on a non-member the call would warn and
        # leave the tensor untouched.
        dist.all_reduce(x, group=group)
    out["x after all_reduce(group=group)"] = x.tolist()
    out["get_pg_count()"] = dist.get_pg_count()

    def split() -> list[int]:
        # split_group partitions a parent group in one call (experimental).
        halves = [list(range(0, world_size, 2)), list(range(1, world_size, 2))]
        return dist.get_process_group_ranks(dist.split_group(split_ranks=halves))

    out["split_group(evens, odds): my group"] = _attempt(split)
    return out


@demo("Groups: collectives on a subset of ranks", slow=True, fast={"world_size": 2})
def groups(world_size: int = 4) -> list[dict[str, Any]]:
    """`new_group` over the first and last rank, the rank translation helpers,
    and a collective restricted to that group."""
    # Use 3 or 4 processes to see non-members; with 2 the group is the world.
    per_rank = parallel.launch(groups_worker, world_size, timeout=_TIMEOUT)
    return _by_rank(per_rank)


# ---------------------------------------------------------------------------
# Object collectives
# ---------------------------------------------------------------------------


def object_collectives_worker(rank: int, world_size: int) -> dict[str, Any]:
    """The four object collectives; each pickles, sends sizes, then sends bytes."""
    out: dict[str, Any] = {}
    config = [{"lr": 0.1}, "adam", 3] if rank == 0 else [None, None, None]
    # The list is filled in place; non-source ranks must pass one of equal length.
    dist.broadcast_object_list(config, src=0)
    out["broadcast_object_list"] = str(config)

    everyone: list[Any] = [None] * world_size
    # Objects may differ in size per rank, which tensors in all_gather may not.
    dist.all_gather_object(everyone, {"rank": rank, "seen": list(range(rank + 1))})
    out["all_gather_object"] = str(everyone)

    collected = [None] * world_size if rank == 0 else None
    dist.gather_object(("metrics of", rank), collected, dst=0)
    out["gather_object"] = str(collected)

    mine: list[Any] = [None]
    parts = [f"shard for rank {r}" for r in range(world_size)] if rank == 0 else None
    dist.scatter_object_list(mine, parts, src=0)
    out["scatter_object_list"] = str(mine)

    # weights_only=True swaps pickle for torch.save / torch.load(weights_only=True):
    # safer, and still enough for tensors and plain containers.
    safe = [{"step": 5}, torch.ones(2)] if rank == 0 else [None, None]
    dist.broadcast_object_list(safe, src=0, weights_only=True)
    out["broadcast_object_list(weights_only=True)"] = str(safe)
    return out


@demo("Object collectives", slow=True, fast={"world_size": 2})
def object_collectives(world_size: int = 2) -> list[dict[str, Any]]:
    """Collectives that carry picklable Python objects instead of tensors."""
    # Results come back as text: the point is which rank ends up with what,
    # and a table cell shows a string more faithfully than a nested object.
    per_rank = parallel.launch(object_collectives_worker, world_size, timeout=_TIMEOUT)
    return _by_rank(per_rank)


# ---------------------------------------------------------------------------
# Key-value stores
# ---------------------------------------------------------------------------


@demo("Key-value stores: TCPStore, FileStore, HashStore")
def key_value_stores(file_store_waits: bool = False) -> list[dict[str, Any]]:
    """The same operations on the three stores, in this process.

    A store is how ranks find each other (`init_process_group` writes each
    rank's address into one), and it is also a small coordination service of
    its own: counters, compare-and-set, waiting for a key.
    """
    wait = timedelta(milliseconds=50)
    rows: dict[str, dict[str, Any]] = {}

    def record(store_name: str, op: str, call: Any) -> None:
        rows.setdefault(op, {"operation": op})[store_name] = str(_attempt(call))

    with tempfile.TemporaryDirectory() as tmp:
        stores: dict[str, dist.Store] = {}
        # In-process only: a dict behind a mutex, handy for tests. The Windows
        # build of torch does not include it.
        if hasattr(dist, "HashStore"):
            stores["HashStore"] = dist.HashStore()
        stores |= {
            # A file with fcntl locking: any process that sees the file can join.
            "FileStore": dist.FileStore(str(Path(tmp) / "store"), 1),
            # A server and clients over TCP. Port 0 asks for a free port, which
            # `.port` then reports; 127.0.0.1 avoids resolving "localhost".
            "TCPStore": dist.TCPStore(
                "127.0.0.1",
                0,
                None,
                True,
                timedelta(seconds=20),
                wait_for_workers=False,
                use_libuv=_LIBUV,
            ),
        }
        names = list(stores)
        for name, store in stores.items():
            record(
                name, 'set("k", "v1"); get("k")', lambda s=store: (s.set("k", "v1"), s.get("k"))[1]
            )
            # add is an atomic counter: this is how ranks count each other in.
            record(name, 'add("n", 5); add("n", 2)', lambda s=store: (s.add("n", 5), s.add("n", 2)))
            record(
                name,
                'check(["k"]), check(["k", "zz"])',
                lambda s=store: (s.check(["k"]), s.check(["k", "zz"])),
            )
            # compare_set writes only if the current value equals the expected
            # one, and returns the value that is stored afterwards.
            record(
                name,
                'compare_set("k", "other", "v2")',
                lambda s=store: s.compare_set("k", "other", "v2"),
            )
            record(
                name, 'compare_set("k", "v1", "v2")', lambda s=store: s.compare_set("k", "v1", "v2")
            )
            record(
                name,
                'append("log", "a"); append("log", "b")',
                lambda s=store: (s.append("log", "a"), s.append("log", "b"), s.get("log"))[2],
            )
            record(
                name,
                "multi_set / multi_get",
                lambda s=store: (s.multi_set(["p", "q"], ["1", "2"]), s.multi_get(["p", "q"]))[1],
            )
            record(name, "num_keys()", lambda s=store: s.num_keys())
            record(name, 'wait(["k"])', lambda s=store: s.wait(["k"], wait))
            # FileStore polls its file about once a second, so a 50 ms timeout
            # still takes a second there; it only joins in when asked to.
            if name != "FileStore" or file_store_waits:
                # Waiting for a key nobody sets is how a missing rank shows up.
                record(name, 'wait(["missing"], 50 ms)', lambda s=store: s.wait(["missing"], wait))
                # get() blocks until the key exists, up to the store's timeout.
                record(
                    name,
                    'get("missing") after set_timeout(50 ms)',
                    lambda s=store: (s.set_timeout(wait), s.get("missing"))[1],
                )
            record(
                name,
                'delete_key("k") twice',
                lambda s=store: (s.delete_key("k"), s.delete_key("k")),
            )
            record(name, "num_keys() after delete", lambda s=store: s.num_keys())
        tcp = stores["TCPStore"]
        try:
            tcp.wait(["nobody sets this"], wait)
            kind = "no error"
        except dist.DistStoreError as err:
            # Store failures have their own type, a subclass of RuntimeError, so a
            # rendezvous problem can be told apart from other runtime errors.
            kind = f"{type(err).__name__}, a RuntimeError: {isinstance(err, RuntimeError)}"
        rows["TCPStore timeout raises"] = {"operation": "a timeout raises", "TCPStore": kind}
        # A second TCPStore object is a client of the first one's server.
        client = dist.TCPStore(
            "127.0.0.1", tcp.port, None, False, timedelta(seconds=20), use_libuv=_LIBUV
        )
        record("TCPStore", "a client store reads n", lambda: client.get("n"))
        # PrefixStore namespaces keys, so several groups can share one store.
        dist.PrefixStore("job1", tcp).set("x", "1")
        record(
            "TCPStore",
            'PrefixStore("job1", store).set("x") is stored as',
            lambda: [key for key in tcp.list_keys() if "x" in key],
        )
    # Every row gets every column, so the table has no holes where a store was left out.
    return [
        {"operation": op, **{name: row.get(name, "") for name in names}} for op, row in rows.items()
    ]


# ---------------------------------------------------------------------------
# Debugging aids
# ---------------------------------------------------------------------------


def monitored_barrier_worker(rank: int, world_size: int, seconds: float) -> str:
    """The last rank never reaches the barrier; the others report what they see."""
    if rank == world_size - 1:
        # Stands in for a rank that hangs or took a different code path.
        time.sleep(seconds + 1.0)
        return "never called monitored_barrier"
    try:
        # A plain barrier() would block here until the group timeout (30 minutes
        # by default) and then fail without naming anyone.
        dist.monitored_barrier(timeout=timedelta(seconds=seconds), wait_all_ranks=True)
        return "passed"
    except RuntimeError as err:
        return str(err).strip().splitlines()[0]


@demo("monitored_barrier names the missing rank", slow=True, fast={"seconds": 0.5})
def monitored_barrier_report(world_size: int = 2, seconds: float = 1.0) -> list[dict[str, Any]]:
    """One rank skips the barrier; rank 0's error says which one (gloo only)."""
    # `seconds` is the barrier's own timeout. Keep it short: the demo cannot
    # finish before it expires, because expiring is what is being shown.
    per_rank = parallel.launch(monitored_barrier_worker, world_size, (seconds,), timeout=_TIMEOUT)
    return [{"rank": rank, "outcome": outcome} for rank, outcome in enumerate(per_rank)]


DEBUG_LEVELS = {
    "OFF": "No extra checks or logging (the default).",
    "INFO": "More logging (shown with TORCH_CPP_LOG_LEVEL=INFO): how DDP was set up, "
    "and the names of parameters that got no gradient when DDP fails.",
    "DETAIL": "Also wraps every process group: before each collective all ranks compare "
    "its fingerprint (operation, shapes, dtypes) and fail with a clear message on a "
    "mismatch. Slower; for debugging only.",
}


def debug_level_worker(rank: int, world_size: int, level: str, path: str) -> dict[str, Any]:
    """A deliberate bug: rank 0 reduces 2 elements while the others reduce 3."""
    # The variable is read when torch.distributed is imported, which has already
    # happened in this process, so re-read it explicitly.
    os.environ["TORCH_DISTRIBUTED_DEBUG"] = level
    dist.set_debug_level_from_env()
    out: dict[str, Any] = {"get_debug_level()": str(dist.get_debug_level())}
    # The group must be created after the level is set: the checking wrapper is
    # installed by init_process_group.
    dist.init_process_group(
        "gloo",
        init_method=Path(path).as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=20),
    )
    x = torch.ones(2 if rank == 0 else 3)
    try:
        dist.all_reduce(x)
        out["all_reduce with mismatched shapes"] = f"no error, returned {x.tolist()}"
    except RuntimeError as err:
        text = str(err).strip().splitlines()[0]
        out["all_reduce with mismatched shapes"] = text[:150] + (" ..." if len(text) > 150 else "")
    return out


@demo("TORCH_DISTRIBUTED_DEBUG: catching a mismatched collective", slow=True)
def debug_levels(level: str = "DETAIL", world_size: int = 2) -> dict[str, Any]:
    """Run a buggy `all_reduce` (different shapes per rank) under a debug level.

    With OFF or INFO the bug surfaces as a silently wrong result on one rank and
    an unrelated-looking network error on another. DETAIL turns it into an error
    that names the operation and both shapes, on every rank.
    """
    if level not in DEBUG_LEVELS:
        raise ValueError(f"level must be one of {list(DEBUG_LEVELS)}")
    with tempfile.TemporaryDirectory() as tmp:
        # The environment variable is set inside the workers only, so this
        # process and later demos keep their debug level.
        per_rank = parallel.launch(
            debug_level_worker,
            world_size,
            (level, str(Path(tmp) / "rendezvous")),
            backend=None,
            timeout=_TIMEOUT,
        )
    return {
        "level": level,
        "meaning": DEBUG_LEVELS[level],
        "ranks": _by_rank(per_rank),
        "levels": [{"TORCH_DISTRIBUTED_DEBUG": k, "effect": v} for k, v in DEBUG_LEVELS.items()],
    }


def profile_worker(rank: int, world_size: int) -> list[str]:
    """Profile two collectives; return the communication events the profiler saw."""
    from torch.profiler import ProfilerActivity, profile

    x = torch.randn(64)
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        dist.all_reduce(x)
        # record_comm renames the events inside it, so a trace can say which
        # layer or phase issued a collective instead of just "gloo:all_reduce".
        with dist.record_comm("my_phase::sync_stats"):
            dist.all_reduce(x)
    names = {event.key for event in prof.key_averages()}
    return sorted(n for n in names if "gloo" in n or "my_phase" in n or "all_reduce" in n)


@demo("Profiling collectives", slow=True, fast={"world_size": 2})
def profile_collectives(world_size: int = 2) -> dict[str, Any]:
    """torch.profiler records collectives like any operator; `record_comm` gives
    them a name of your choice."""
    # The profiler runs inside each worker: it records the process it is in,
    # so profiling the parent would only show it waiting.
    per_rank = parallel.launch(profile_worker, world_size, timeout=_TIMEOUT)
    return {
        "events seen on rank 0": per_rank[0],
        "same on every rank": len({*map(tuple, per_rank)}) == 1,
    }


# ---------------------------------------------------------------------------
# A whole computation, distributed and not
# ---------------------------------------------------------------------------


def shard_mean_worker(rank: int, world_size: int, n: int, seed: int) -> dict[str, Any]:
    """Mean and variance of a dataset of which this rank holds one shard."""
    # Every rank rebuilds the same data from the seed and keeps every
    # world_size-th element: no element is seen twice or skipped.
    data = torch.randn(n, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    shard = data[rank::world_size]
    # Shards differ in size when n is not divisible, so averaging the local
    # means would be wrong. Sum the sufficient statistics instead.
    stats = torch.stack([shard.sum(), shard.pow(2).sum(), torch.tensor(float(len(shard)))])
    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    total, squares, count = stats.tolist()
    mean = total / count
    return {
        "shard size": len(shard),
        "local mean": float(shard.mean()),
        "global mean": mean,
        "global variance": squares / count - mean**2,
    }


@demo("A mean over shards equals the single-process mean", slow=True, fast={"world_size": 2})
def distributed_mean(world_size: int = 3, n: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Compute a dataset's mean and variance from per-rank shards with one
    `all_reduce`, and compare with the single-process answer."""
    per_rank = parallel.launch(shard_mean_worker, world_size, (n, seed), timeout=_TIMEOUT)
    # The reference: the same data in this process, no communication at all.
    data = torch.randn(n, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    reference_mean = float(data.mean())
    reference_var = float(data.var(correction=0))
    return {
        "shard sizes": [result["shard size"] for result in per_rank],
        "local means (differ)": [round(result["local mean"], 6) for result in per_rank],
        "mean of local means (wrong when shards differ in size)": sum(
            result["local mean"] for result in per_rank
        )
        / world_size,
        "distributed mean (same on every rank)": per_rank[0]["global mean"],
        "single-process mean": reference_mean,
        "distributed variance": per_rank[0]["global variance"],
        "single-process variance": reference_var,
        "all ranks agree": all(r["global mean"] == per_rank[0]["global mean"] for r in per_rank),
        "equal": abs(per_rank[0]["global mean"] - reference_mean) < 1e-12
        and abs(per_rank[0]["global variance"] - reference_var) < 1e-12,
    }
