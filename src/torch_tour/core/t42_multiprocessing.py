"""core/42 · Multiprocessing and futures.

Python threads share one interpreter lock, so CPU-bound work is spread over
processes instead. torch.multiprocessing is the standard library module plus one
thing: tensors sent to another process are moved into shared memory instead of
being copied. That is what makes DataLoader workers cheap and Hogwild training
possible. torch.futures is the small promise type that asynchronous torch APIs
return.

Docs: https://docs.pytorch.org/docs/2.15/multiprocessing.html
      https://docs.pytorch.org/docs/2.15/notes/multiprocessing.html
      https://docs.pytorch.org/docs/2.15/futures.html
"""

from __future__ import annotations

import os
import queue as queue_errors
import sys
import threading
from collections.abc import Iterator
from typing import Any

import torch
import torch.multiprocessing as mp
from torch import nn

from torch_tour import data
from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/42",
    title="Multiprocessing and futures",
    summary=(
        "Share tensors between processes without copying, start workers with spawn so "
        "the code also runs on Windows and with CUDA, train one model from several "
        "processes (Hogwild), and chain asynchronous results with torch.futures."
    ),
    apis=(
        Api("torch.multiprocessing.get_all_sharing_strategies"),
        Api("torch.multiprocessing.get_sharing_strategy"),
        Api("torch.multiprocessing.set_sharing_strategy"),
        Api("torch.multiprocessing.spawn"),
        Api("torch.multiprocessing.start_processes"),
        Api("torch.multiprocessing.ProcessContext"),
        Api("torch.multiprocessing.ProcessRaisedException"),
        Api("torch.multiprocessing.get_context"),
        Api("torch.multiprocessing.Queue"),
        Api("torch.Tensor.share_memory_"),
        Api("torch.Tensor.is_shared"),
        Api("torch.nn.Module.share_memory"),
        Api("torch.futures.Future"),
        Api("torch.futures.Future.set_result"),
        Api("torch.futures.Future.set_exception"),
        Api("torch.futures.Future.wait"),
        Api("torch.futures.Future.value"),
        Api("torch.futures.Future.done"),
        Api("torch.futures.Future.then"),
        Api("torch.futures.Future.add_done_callback"),
        Api("torch.futures.collect_all"),
        Api("torch.futures.wait_all"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/multiprocessing.html",
        "https://docs.pytorch.org/docs/2.15/notes/multiprocessing.html",
        "https://docs.pytorch.org/docs/2.15/futures.html",
        "https://github.com/pytorch/examples/tree/main/mnist_hogwild",
    ),
)

# How long the parent waits for a worker before giving up. Spawned workers have
# to import torch first, which takes seconds on a busy machine.
TIMEOUT = 120.0


def _stop(processes: list[Any]) -> None:
    """Join workers with a timeout and terminate any that are still alive, so a
    stuck child can never outlive (or hang) the demo that started it."""
    for process in processes:
        process.join(timeout=10)
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)


def _receive(channel: Any, processes: list[Any]) -> Any:
    """Read one item from a queue, giving up early when no worker is left to send it.

    A plain get(timeout=...) would sit out the whole timeout after a worker has
    crashed. Polling in short steps notices the dead process within a second.
    """
    waited = 0.0
    while True:
        try:
            return channel.get(timeout=0.5)
        except queue_errors.Empty:
            waited += 0.5
            alive = any(process.is_alive() for process in processes)
            if (not alive and channel.empty()) or waited > TIMEOUT:
                state = "timed out" if alive else "exited without reporting"
                raise RuntimeError(f"a worker process {state}") from None


@demo("Sharing strategies and start methods")
def sharing_strategies() -> dict[str, Any]:
    """How shared tensors are passed around on this platform, and how workers can start."""
    strategies = sorted(mp.get_all_sharing_strategies())
    current = mp.get_sharing_strategy()
    try:
        # file_system exists on every platform. The setting is process-wide, so
        # it is switched only long enough to read it back.
        mp.set_sharing_strategy("file_system")
        switched = mp.get_sharing_strategy()
    finally:
        mp.set_sharing_strategy(current)
    return {
        "platform": sys.platform,
        "get_all_sharing_strategies()": strategies,
        "get_sharing_strategy()": current,
        "after set_sharing_strategy('file_system')": switched,
        "restored": mp.get_sharing_strategy(),
        # file_descriptor (the Linux default): the shared segment is unlinked at
        # once and kept alive by an open descriptor in each process. Nothing can
        # leak, but each shared tensor costs a descriptor, so many small tensors
        # can hit the `ulimit -n` limit ("too many open files").
        "file_descriptor": "no leaks; one open file descriptor per shared tensor",
        # file_system: segments are named files that are reopened on demand. No
        # descriptor limit, but a crashed process leaves files behind, which a
        # helper daemon (torch_shm_manager) cleans up.
        "file_system": "no descriptor limit; a daemon removes segments after crashes",
        "start methods here": mp.get_all_start_methods(),
        "default start method": mp.get_context().get_start_method(),
    }


@demo("share_memory_ and is_shared")
def shared_memory_tensor(n: int = 6) -> dict[str, Any]:
    """Move a tensor's storage into shared memory, in place."""
    t = torch.arange(float(n))
    before = t.is_shared()
    view = t[:2]
    # In place: the tensor object stays the same, its storage moves to a shared
    # segment. Views created earlier follow, because they use the same storage.
    same_object = t.share_memory_() is t
    model = nn.Linear(4, 2)
    # share_memory() on a module does this for every parameter and buffer. It
    # is what lets several processes update one set of weights.
    model.share_memory()
    return {
        "is_shared() before": before,
        "is_shared() after share_memory_()": t.is_shared(),
        "share_memory_() returns the same tensor": same_object,
        "a view made earlier is shared too": view.is_shared(),
        # A new tensor computed from a shared one lives in ordinary memory again.
        "(t * 2).is_shared()": (t * 2).is_shared(),
        "t.clone().is_shared()": t.clone().is_shared(),
        "parameters shared after model.share_memory()": all(
            p.is_shared() for p in model.parameters()
        ),
        # Tensors on an accelerator are shared by handle, never moved to host
        # shared memory, and is_shared() is always True for CUDA tensors.
        "accelerator tensors": "shared through device handles; share_memory_() is a no-op",
    }


@demo("Start methods: spawn, fork, forkserver")
def start_methods() -> list[dict[str, Any]]:
    """What each way of starting a process copies, and why this project always uses spawn."""
    available = mp.get_all_start_methods()
    # A context is a multiprocessing module bound to one start method. Using a
    # context instead of set_start_method() leaves the global default alone, so
    # libraries with other needs are not affected.
    spawn_context = mp.get_context("spawn")
    rows = [
        {
            "method": "spawn",
            "child starts as": "a fresh interpreter that imports your module",
            "needs": "top-level worker functions, picklable arguments, a __main__ guard",
            "with CUDA": "safe: the child initializes CUDA itself",
            "platforms": "all (the only one on Windows, default on macOS)",
        },
        {
            "method": "fork",
            "child starts as": "a copy of the parent's memory at that instant",
            "needs": "nothing, which is why it is tempting",
            # The CUDA runtime keeps state (threads, driver handles) that does
            # not survive a fork: a forked child that touches CUDA after the
            # parent initialized it fails with "Cannot re-initialize CUDA in
            # forked subprocess". Locks held by other threads are copied locked.
            "with CUDA": "broken once the parent has initialized CUDA",
            "platforms": "POSIX only",
        },
        {
            "method": "forkserver",
            "child starts as": "a fork of a small clean server process",
            "needs": "the same as spawn",
            "with CUDA": "safe: the server never touched CUDA",
            "platforms": "POSIX only (Python's default on Linux since 3.14)",
        },
    ]
    for row in rows:
        row["available here"] = row["method"] in available
    rows[0]["context type"] = type(spawn_context).__name__
    return rows


def _increment_worker(inbox: Any, done: Any) -> None:
    """Runs in the child: change the received tensor in place, then report."""
    tensor = inbox.get(timeout=TIMEOUT)
    tensor += 1
    done.put((os.getpid(), tensor.is_shared(), tensor.sum().item()))


@demo("A child process changes the parent's tensor", slow=True)
def shared_between_processes(n: int = 5) -> dict[str, Any]:
    """Send a tensor through a Queue and watch the child's in-place change arrive.

    Only a handle to the shared segment travels through the queue. Parent and
    child then address the same bytes: no copy on the way in, none on the way
    back, and no lock, so concurrent writers must coordinate themselves.
    """
    # The spawn context makes this run the same on Linux, macOS and Windows.
    ctx = mp.get_context("spawn")
    tensor = torch.zeros(n)
    before = tensor.is_shared()
    inbox, done = ctx.Queue(), ctx.Queue()
    process = ctx.Process(target=_increment_worker, args=(inbox, done))
    process.start()
    try:
        # Putting a tensor on a torch.multiprocessing queue moves its storage
        # to shared memory first. The tensor you hold is the shared one from
        # then on.
        inbox.put(tensor)
        child_pid, shared_in_child, child_sum = _receive(done, [process])
    finally:
        _stop([process])
    return {
        "is_shared() before put": before,
        "is_shared() after put": tensor.is_shared(),
        "parent pid": os.getpid(),
        "child pid": child_pid,
        "shared in the child": shared_in_child,
        "sum the child computed after += 1": child_sum,
        # The parent never wrote to the tensor, yet it sees the ones.
        "tensor as the parent sees it now": tensor.tolist(),
        "child exit code": process.exitcode,
    }


def _fill_worker(index: int, result: torch.Tensor, fail_in: int) -> None:
    """Entry point for spawn(): called as fn(process_index, *args)."""
    if index == fail_in:
        raise ValueError(f"worker {index} was asked to fail")
    # Intra-op threads multiply with processes; one each avoids oversubscription.
    torch.set_num_threads(1)
    result[index] = (index + 1) * 10


@demo(
    "torch.multiprocessing.spawn and start_processes",
    slow=True,
    fast={"nprocs": 1, "show_error": False},
)
def spawn_and_join(nprocs: int = 2, show_error: bool = True) -> dict[str, Any]:
    """Start several workers with one call, join them, and see how errors travel.

    spawn() adds what a hand-written loop over Process objects lacks: if one
    worker dies, the others are terminated and the parent gets an exception
    carrying the child's traceback.
    """
    result = torch.zeros(nprocs).share_memory_()
    # join=True blocks until every worker has finished. Each worker receives its
    # index as the first argument.
    mp.spawn(_fill_worker, args=(result, -1), nprocs=nprocs, join=True)
    out: dict[str, Any] = {"filled by spawn(join=True)": result.tolist()}

    result.zero_()
    # start_processes is the same with a choice of start method. join=False
    # returns a context whose join(timeout) reports True once all workers are
    # done, so the parent can do other work in between.
    context = mp.start_processes(
        _fill_worker, args=(result, -1), nprocs=nprocs, join=False, start_method="spawn"
    )
    # The docs page lists this class under its old name, SpawnContext; since
    # torch 1.4 the object returned is a ProcessContext.
    out["context type"] = type(context).__name__
    out["is a ProcessContext"] = isinstance(context, mp.ProcessContext)
    out["worker pids are distinct from the parent"] = os.getpid() not in context.pids()
    try:
        waited = 0.0
        while not context.join(timeout=1.0):
            waited += 1.0
            if waited > TIMEOUT:
                raise RuntimeError("workers did not finish in time")
    finally:
        _stop(context.processes)
    out["filled by start_processes(join=False)"] = result.tolist()

    if show_error:
        try:
            mp.spawn(_fill_worker, args=(result, 0), nprocs=nprocs, join=True)
            out["error from a failing worker"] = "none"
        except mp.ProcessRaisedException as err:
            # The child's traceback is part of the message.
            lines = str(err).strip().splitlines()
            out["error from a failing worker"] = f"{type(err).__name__}: {lines[-1]}"
            out["the message includes the child traceback"] = "Traceback" in str(err)
    return out


def _hogwild_worker(
    rank: int, model: nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int, lr: float, log: Any
) -> None:
    """One Hogwild trainer: ordinary SGD on its shard, writing into the shared weights."""
    # Each process would otherwise start a full thread pool; with several
    # processes that is more threads than cores and everything slows down.
    torch.set_num_threads(1)
    torch.manual_seed(rank)
    # The optimizer is created here, in the child. Its state is private to the
    # process; only the parameters themselves are shared.
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    for step in range(1, steps + 1):
        batch = torch.randint(0, x.shape[0], (32,))
        loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
        optimizer.zero_grad()
        loss.backward()
        # No lock: updates from different processes may overwrite each other.
        # Hogwild works because such collisions are rare and SGD tolerates noise.
        optimizer.step()
        log.put((rank, step, loss.item()))
    log.put((rank, None, None))  # sentinel: this worker is done


@demo("Hogwild: several processes train one model", slow=True, fast={"processes": 2, "steps": 15})
def hogwild_training(
    processes: int = 2, steps: int = 60, lr: float = 0.1, seed: int = 0
) -> Iterator[dict[str, Any]]:
    """Asynchronous SGD on CPU: every process updates the same shared weights.

    Yields one record per optimizer step of any worker, as it arrives. The
    parent never trains; its model improves because the workers write into the
    memory its parameters live in.
    """
    x, y = data.blobs(n=600, classes=3, seed=seed)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 3))
    # Must happen before the processes start: this is what makes the workers'
    # copies of the model point at the parent's parameters.
    model.share_memory()
    # Gradients are not shared: each process allocates its own .grad tensors.
    x.share_memory_()
    y.share_memory_()

    with torch.no_grad():
        loss_before = nn.functional.cross_entropy(model(x), y).item()
    ctx = mp.get_context("spawn")
    log = ctx.Queue()
    workers = []
    for rank in range(processes):
        # Every worker sees the whole dataset here and samples its own batches;
        # the official example gives each worker its own DataLoader instead.
        args = (rank, model, x, y, steps, lr, log)
        workers.append(ctx.Process(target=_hogwild_worker, args=args))
    for worker in workers:
        worker.start()

    try:
        running = processes
        while running:
            rank, step, loss = _receive(log, workers)
            if step is None:
                running -= 1
                continue
            yield {"process": rank, "step": step, "loss": loss}
        with torch.no_grad():
            loss_after = nn.functional.cross_entropy(model(x), y).item()
        yield {
            "process": -1,  # the parent, which only evaluated
            "step": steps,
            "loss": loss_after,
            "parent loss before": loss_before,
            "parent loss after": loss_after,
            "parameters shared": all(p.is_shared() for p in model.parameters()),
        }
    finally:
        # Also reached when the caller stops iterating early.
        _stop(workers)


@demo("Pitfalls: threads times processes, and others")
def multiprocessing_pitfalls(processes: int = 4) -> list[dict[str, Any]]:
    """The mistakes that make multiprocess torch code slow, stuck or wrong."""
    threads = torch.get_num_threads()
    cores = os.cpu_count() or 1
    return [
        {
            "pitfall": "oversubscription",
            # Computed for this machine: what `processes` workers would start.
            "here": f"{processes} processes x {threads} threads = {processes * threads} "
            f"threads on {cores} cores",
            "fix": "torch.set_num_threads(1) at the start of every worker",
        },
        {
            "pitfall": "fork after CUDA was initialized",
            "here": f"CUDA initialized in this process: {torch.cuda.is_initialized()}",
            "fix": "use the spawn (or forkserver) context",
        },
        {
            "pitfall": "worker function defined inside a function or notebook cell",
            "here": "spawn pickles the function by module and name",
            "fix": "define workers at the top level of an importable module",
        },
        {
            "pitfall": "joining before draining a queue",
            "here": "a child blocks at exit until its queued items are consumed",
            "fix": "read everything from the queue first, then join with a timeout",
        },
        {
            "pitfall": "too many open files",
            "here": f"sharing strategy: {mp.get_sharing_strategy()}",
            "fix": "send fewer, larger tensors; raise `ulimit -n`; or use file_system",
        },
        {
            "pitfall": "sender frees a CUDA tensor the receiver still uses",
            "here": "CUDA tensors are reference counted across processes by the sender",
            "fix": "keep the tensor alive in the sender until the receiver is done",
        },
    ]


@demo("torch.futures.Future")
def future_basics(value: float = 41.0, delay: float = 0.05) -> dict[str, Any]:
    """Complete a Future by hand, chain a computation onto it, and wait for one
    that another thread completes."""
    future: torch.futures.Future = torch.futures.Future()
    seen = []
    # then() returns a new Future holding the callback's return value, so
    # steps can be chained without blocking. The callback receives the finished
    # Future and reads it with wait() or value().
    plus_one = future.then(lambda done: done.wait() + 1)
    # add_done_callback is the cheaper form for side effects: no new Future.
    future.add_done_callback(lambda done: seen.append(done.value()))
    done_before = future.done()
    future.set_result(value)

    # wait() blocks until some other thread sets the result. This is the shape
    # of every asynchronous torch API that hands out a Future (rpc_async,
    # jit-style forks): start work, keep going, wait when you need the answer.
    late: torch.futures.Future = torch.futures.Future()
    timer = threading.Timer(delay, lambda: late.set_result(torch.ones(2)))
    timer.start()
    late_value = late.wait()
    timer.join()

    failed: torch.futures.Future = torch.futures.Future()
    # A Future can also carry an error; it is raised where the value is read.
    failed.set_exception(ValueError("the computation failed"))
    try:
        failed.wait()
        error = "none"
    except ValueError as err:
        error = f"ValueError: {err}"
    return {
        "done() before set_result": done_before,
        "done() after set_result": future.done(),
        "wait()": future.wait(),
        "value()": future.value(),
        "then(lambda f: f.wait() + 1).wait()": plus_one.wait(),
        "add_done_callback saw": seen,
        "value set by another thread": late_value.tolist(),
        "wait() on a failed future raises": error,
    }


def _wait_all_with_a_failure() -> str:
    """wait_all over a finished future and a failed one: the error is raised."""
    ok: torch.futures.Future = torch.futures.Future()
    ok.set_result(0)
    broken: torch.futures.Future = torch.futures.Future()
    broken.set_exception(RuntimeError("one of them failed"))
    try:
        torch.futures.wait_all([ok, broken])
    except RuntimeError as err:
        return f"RuntimeError: {err}"
    return "none"


@demo("collect_all and wait_all")
def future_groups(count: int = 3) -> dict[str, Any]:
    """Combine several futures into one, or wait for all of them at once."""
    futures = [torch.futures.Future() for _ in range(count)]
    # collect_all does not block: it returns a Future that completes when the
    # last input does, so "all of them" can itself be chained with then().
    combined = torch.futures.collect_all(futures)
    total = combined.then(lambda done: sum(f.wait() for f in done.wait()))
    progress = []
    for i, future in enumerate(futures):
        future.set_result(i * 10)
        progress.append(combined.done())

    # wait_all blocks and returns the values. If any input failed, it raises
    # that error.
    values = torch.futures.wait_all(futures)
    if sys.platform == "win32":
        # On native Windows, torch 2.15 ends the whole Python process here,
        # without an exception (seen on GitHub's Windows runners; the test
        # suite checks it in a subprocess). So this step only runs elsewhere.
        error = "skipped on Windows: wait_all with a failed future ends the process"
    else:
        error = _wait_all_with_a_failure()
    return {
        "combined.done() after each set_result": progress,
        # The combined future holds the futures themselves, not their values.
        "collect_all(...).wait() returns": type(combined.wait()[0]).__name__,
        "sum chained with then()": total.wait(),
        "wait_all(futures)": values,
        "wait_all with a failed future": error,
    }
