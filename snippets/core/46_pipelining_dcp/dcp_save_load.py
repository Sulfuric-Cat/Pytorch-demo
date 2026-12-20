"""Distributed checkpoint: who writes what, and loading with other ranks

From torch-tour core/46, Pipelining and distributed checkpoint. Runs on its own; needs torch.

Generated from src/torch_tour/core/t46_pipelining_dcp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import multiprocessing
import multiprocessing.connection
import os
import pickle
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save, torch_save_to_dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


# Generous on purpose: this bounds a hang, it is not the expected duration.
# Importing torch in each worker alone can take seconds on a busy machine.
DEFAULT_TIMEOUT = 120.0


# After the first failure the other ranks get this long to finish or fail on
# their own (their error messages are useful) before they are terminated.
_GRACE = 5.0


@dataclass(frozen=True)
class Report:
    """One message from a worker: an intermediate record or its return value."""

    rank: int
    value: Any
    final: bool  # True for the worker function's return value


class WorkerError(RuntimeError):
    """One or more workers failed. `failures` maps rank to its traceback or reason."""

    def __init__(self, failures: dict[int, str]) -> None:
        self.failures = dict(sorted(failures.items()))
        parts = [f"--- rank {rank} ---\n{text.rstrip()}" for rank, text in self.failures.items()]
        super().__init__("distributed workers failed:\n" + "\n".join(parts))


def launch(
    fn: Callable[..., Any],
    world_size: int = 2,
    args: tuple = (),
    *,
    backend: str | None = "gloo",
    timeout: float = DEFAULT_TIMEOUT,
) -> list[Any]:
    """Run `fn(rank, world_size, *args)` on `world_size` processes; return the
    results ordered by rank. Records sent with `report` are dropped; use `stream`
    to see them."""
    events = stream(fn, world_size, args, backend=backend, timeout=timeout)
    results = {event.rank: event.value for event in events if event.final}
    return [results[rank] for rank in range(world_size)]


def stream(
    fn: Callable[..., Any],
    world_size: int = 2,
    args: tuple = (),
    *,
    backend: str | None = "gloo",
    timeout: float = DEFAULT_TIMEOUT,
) -> Iterator[Report]:
    """Like `launch`, but yield every `Report` as it arrives, so a GUI can draw
    a loss curve while the workers train.

    `backend="gloo"` initializes the default process group in each worker before
    `fn` runs and destroys it afterwards. `backend=None` only starts and
    supervises the processes; use it when `fn` does its own initialization
    (demos about `init_process_group` itself, or RPC, which has its own).

    Raises `Unavailable` when this machine cannot form a group at all, and
    `WorkerError` (with each failed rank's traceback) when a worker raises,
    dies, or does not finish within `timeout` seconds.
    """
    if world_size < 1:
        raise ValueError("world_size must be at least 1")
    if backend is not None:
        _require_backend(backend)

    # A context object instead of set_start_method(): the latter is global and
    # would change how every other library in this process starts children.
    ctx = multiprocessing.get_context("spawn")
    procs: list[Any] = []
    readers: dict[Any, int] = {}
    finished: set[int] = set()
    failures: dict[int, str] = {}
    init_failed = False
    deadline = time.monotonic() + timeout

    with tempfile.TemporaryDirectory(prefix="torch_tour_dist_") as tmp:
        store = str(Path(tmp) / "rendezvous")
        try:
            for rank in range(world_size):
                reader, writer = ctx.Pipe(duplex=False)
                proc = ctx.Process(
                    target=_bootstrap,
                    args=(fn, rank, world_size, args, backend, store, timeout, writer),
                    name=f"torch-tour-rank{rank}",
                )
                proc.start()
                # The parent must drop its copy of the write end, otherwise the
                # pipe never reports end-of-file when the worker dies.
                writer.close()
                procs.append(proc)
                readers[reader] = rank

            while readers:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    for rank in readers.values():
                        failures.setdefault(
                            rank, f"did not finish within {timeout:.0f} s and was terminated"
                        )
                    break
                for reader in multiprocessing.connection.wait(list(readers), timeout=remaining):
                    rank = readers[reader]
                    try:
                        kind, _, payload = pickle.loads(reader.recv_bytes())
                    except (EOFError, OSError):
                        # End of file: the worker is gone. Without a result or an
                        # error message before that, it died without a traceback.
                        del readers[reader]
                        reader.close()
                        if rank not in finished and rank not in failures:
                            procs[rank].join(1.0)
                            code = procs[rank].exitcode
                            failures[rank] = f"exited with code {code} without reporting a result"
                        continue
                    if kind == "record":
                        yield Report(rank, payload, final=False)
                    elif kind == "result":
                        finished.add(rank)
                        yield Report(rank, payload, final=True)
                    else:
                        failures[rank] = payload
                        init_failed = init_failed or kind == "init_error"
                if failures:
                    # Peers of a dead rank usually block in a collective. Do not
                    # wait the whole timeout for them.
                    deadline = min(deadline, time.monotonic() + _GRACE)
        finally:
            # Runs on success, on errors and when the consumer abandons the
            # generator: no worker may outlive the call.
            _stop(procs, wait=2.0 if not failures else 0.0)
            for reader in readers:
                reader.close()

    if init_failed:
        reason = next(iter(failures.values())).strip().splitlines()[-1]
        raise Unavailable(
            f"A {backend} process group of {world_size} local processes could not be formed "
            f"on this machine: {reason[:300]}",
            "Check that local TCP connections between processes are allowed.",
        )
    if failures:
        raise WorkerError(failures)


def _require_backend(backend: str) -> None:
    import torch.distributed as dist

    if not dist.is_available():
        raise Unavailable("This build of torch was compiled without torch.distributed.")
    if not dist.is_backend_available(backend):
        raise Unavailable(
            f"The {backend!r} backend of torch.distributed is not available in this build."
        )


def _stop(procs: list[Any], wait: float) -> None:
    """Join the workers; terminate, then kill, whichever is still running."""
    end = time.monotonic() + wait
    for proc in procs:
        proc.join(max(0.0, end - time.monotonic()))
    for proc in procs:
        if proc.is_alive():
            proc.terminate()
    for proc in procs:
        proc.join(3.0)
        if proc.is_alive():  # ignored SIGTERM, for example stuck in native code
            proc.kill()
            proc.join(3.0)
        proc.close()


def _exit_with_parent() -> None:
    """Worker side: stop when the parent disappears.

    `finally` in the parent covers every normal path, but not the parent being
    killed outright. Without this thread the workers would then wait in a
    collective until the group timeout, as orphan processes.
    """
    parent = multiprocessing.parent_process()
    while parent is not None and parent.is_alive():
        time.sleep(1.0)
    os._exit(1)


def _bootstrap(
    fn: Callable[..., Any],
    rank: int,
    world_size: int,
    args: tuple,
    backend: str | None,
    store_path: str,
    timeout: float,
    pipe: multiprocessing.connection.Connection,
) -> None:
    """Entry point of every worker process."""
    global _pipe, _rank
    _pipe, _rank = pipe, rank
    threading.Thread(target=_exit_with_parent, daemon=True).start()
    # Each worker would otherwise start one intra-op thread per core, and N
    # workers would fight over the same cores (oversubscription).
    torch.set_num_threads(1)
    import torch.distributed as dist

    stage = "init_error"
    try:
        if backend is not None:
            # Explicit store + rank + world_size is the first of the two documented
            # ways to initialize; the group timeout makes a lost peer an error.
            dist.init_process_group(
                backend,
                store=dist.FileStore(store_path, world_size),
                rank=rank,
                world_size=world_size,
                timeout=timedelta(seconds=timeout),
            )
        stage = "error"
        result = fn(rank, world_size, *args)
        message = pickle.dumps(("result", rank, result))
    except BaseException:
        message = pickle.dumps((stage, rank, traceback.format_exc()))
    finally:
        # The docs ask every rank to destroy its groups explicitly; relying on
        # garbage collection at interpreter exit can hang with several groups.
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass
    pipe.send_bytes(message)
    pipe.close()


_TIMEOUT = 120.0


class RecordingSavePlanner(dcp.DefaultSavePlanner):
    """The default planner, plus a record of the plans it makes."""

    def __init__(self) -> None:
        super().__init__()
        self.local: list[dict[str, Any]] = []
        self.global_items: list[list[str]] = []

    def create_local_plan(self) -> dcp.SavePlan:
        # Step 1 on every rank: one WriteItem per tensor piece or object it holds.
        plan = super().create_local_plan()
        self.local = [_write_item(item) for item in plan.items]
        return plan

    def create_global_plan(self, all_plans: list[dcp.SavePlan]):
        # Step 2 on the coordinator only: look at all ranks' plans together and
        # drop duplicates, so a replicated value is written once.
        plans, metadata = super().create_global_plan(all_plans)
        self.global_items = [[item.index.fqn for item in plan.items] for plan in plans]
        return plans, metadata


def _write_item(item: Any) -> dict[str, Any]:
    chunk = item.tensor_data.chunk if item.tensor_data is not None else None
    return {
        "key": item.index.fqn,
        "type": item.type.name,
        "offsets": tuple(chunk.offsets) if chunk is not None else "",
        "sizes": tuple(chunk.sizes) if chunk is not None else "",
    }


class RecordingLoadPlanner(dcp.DefaultLoadPlanner):
    """The default load planner, plus a record of what this rank reads."""

    def __init__(self) -> None:
        super().__init__()
        self.reads: list[dict[str, Any]] = []

    def create_local_plan(self) -> dcp.LoadPlan:
        plan = super().create_local_plan()
        # A ReadItem copies a box from a stored chunk into this rank's tensor.
        self.reads = [
            {
                "key": item.dest_index.fqn,
                "stored chunk starts at": tuple(item.storage_index.offset or ()),
                "read from (in chunk)": tuple(item.storage_offsets),
                "into (in my shard)": tuple(item.dest_offsets),
                "size": tuple(item.lengths),
            }
            for item in plan.items
        ]
        return plan


def _matrix(rows: int = 6, cols: int = 4) -> torch.Tensor:
    return torch.arange(float(rows * cols)).reshape(rows, cols)


def dcp_save_worker(rank: int, world_size: int, folder: str) -> dict[str, Any]:
    """Save a state dict with sharded, replicated and per-rank values; then
    load it back into a different sharding."""
    mesh = init_device_mesh("cpu", (world_size,))
    state = {
        "weight": distribute_tensor(_matrix(), mesh, [Shard(0)]),
        "bias": distribute_tensor(torch.arange(4.0), mesh, [Replicate()]),
        # A plain tensor with the same key on every rank counts as replicated:
        # DCP writes one copy. Values that differ per rank would be lost.
        "rank_value": torch.tensor([float(rank)]),
        "step": 7,
        "config": {"lr": 0.1},
    }
    planner = RecordingSavePlanner()
    # Collective: every rank must call save with the same keys.
    dcp.save(state, checkpoint_id=folder, planner=planner)
    out: dict[str, Any] = {"local plan": planner.local}
    if rank == 0:
        out["global plan (keys each rank writes)"] = planner.global_items
    # Load into Shard(1) on the same ranks: resharding happens while reading.
    target = {
        "weight": distribute_tensor(torch.zeros(6, 4), mesh, [Shard(1)]),
        "step": 0,
        "config": {"lr": 0.0},
    }
    reader = RecordingLoadPlanner()
    dcp.load(target, storage_reader=dcp.FileSystemReader(folder), planner=reader)
    out["loaded as Shard(1)"] = target["weight"].to_local()
    out["loaded step, config"] = (target["step"], target["config"])
    return out


def dcp_load_worker(rank: int, world_size: int, folder: str) -> dict[str, Any]:
    """Load a checkpoint written by a different number of ranks."""
    mesh = init_device_mesh("cpu", (world_size,))
    target = {"weight": distribute_tensor(torch.zeros(6, 4), mesh, [Shard(0)])}
    planner = RecordingLoadPlanner()
    dcp.load(target, checkpoint_id=folder, planner=planner)
    return {"my rows": target["weight"].to_local(), "reads": planner.reads}


def dcp_save_load(world_size: int = 2) -> dict[str, Any]:
    """Save from `world_size` ranks, list the files, then load the same
    checkpoint with a different sharding, with world_size + 1 ranks, and in
    this single process without any process group."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = str(Path(tmp) / "checkpoint")
        saved = launch(dcp_save_worker, world_size, (folder,), timeout=_TIMEOUT)
        files = [
            {"file": p.name, "bytes": p.stat().st_size} for p in sorted(Path(folder).iterdir())
        ]
        # The .metadata file maps every key to the chunks that hold it (a
        # TensorStorageMetadata per tensor), so a reader can find any piece
        # without knowing who wrote it.
        metadata = dcp.FileSystemReader(folder).read_metadata()
        chunks = [
            {
                "key": key,
                "kind": type(entry).__name__,
                "chunks (offsets, sizes)": [
                    (tuple(c.offsets), tuple(c.sizes)) for c in getattr(entry, "chunks", [])
                ],
            }
            for key, entry in metadata.state_dict_metadata.items()
        ]
        loaded = launch(dcp_load_worker, world_size + 1, (folder,), timeout=_TIMEOUT)
        # No process group in this process: load (and save) then work on one
        # rank. no_dist=True says so; without it DCP warns and assumes the same.
        single = {"weight": torch.zeros(6, 4), "rank_value": torch.zeros(1), "step": 0}
        dcp.load(single, checkpoint_id=folder, no_dist=True)
        # Conversion to a plain torch.save file for tools that know only that.
        dcp_to_torch_save(folder, Path(tmp) / "plain.pt")
        plain = torch.load(Path(tmp) / "plain.pt", weights_only=True)
        torch_save_to_dcp(Path(tmp) / "plain.pt", Path(tmp) / "back")
        back_files = sorted(p.name for p in (Path(tmp) / "back").iterdir())
    return {
        "files": files,
        "metadata": chunks,
        "local plans": [
            {"rank": r, **item} for r, s in enumerate(saved) for item in s["local plan"]
        ],
        "global plan (keys each rank writes)": saved[0]["global plan (keys each rank writes)"],
        "loaded as Shard(1), per rank": [s["loaded as Shard(1)"] for s in saved],
        "loaded step, config": saved[0]["loaded step, config"],
        f"rows per rank when loaded by {world_size + 1} ranks": [r["my rows"] for r in loaded],
        f"read items of the {world_size + 1} ranks": [
            {"rank": r, **item} for r, result in enumerate(loaded) for item in result["reads"]
        ],
        "single process: weight equals the saved matrix": torch.equal(single["weight"], _matrix()),
        "single process: rank_value (only one rank's copy was saved)": single["rank_value"].item(),
        "dcp_to_torch_save keys": sorted(plain),
        "torch_save_to_dcp files": back_files,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(dcp_save_load())
