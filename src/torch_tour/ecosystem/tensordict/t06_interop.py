"""tensordict/06 · Functional calls, vmap, compile and sharing between processes.

The parameters of a module are a nested dictionary of tensors, which makes
them a TensorDict. Once they are, swapping weights into a module (a target
network, a meta-learning inner step), stacking the weights of many models and
running them all with one torch.vmap (an ensemble), or taking gradients with
torch.func are one-liners. TensorDicts also pass through torch.compile and
torch.export, and they cross process boundaries without copies through shared
memory or memory-mapped files.

Docs: https://docs.pytorch.org/tensordict/stable/reference/nn.html
      https://docs.pytorch.org/tensordict/stable/tutorials/export.html
      https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDict.html
      https://docs.pytorch.org/tensordict/stable/fx.html
"""

from __future__ import annotations

import multiprocessing
import os
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from torch_tour.env import optional_import, require
from torch_tour.registry import Api, Topic, demo
from torch_tour.training import Step, grad_norm

tensordict = optional_import("tensordict")
tdn = optional_import("tensordict.nn")
td_proto = optional_import("tensordict.prototype")

_TD = "tensordict.TensorDict"

TOPIC = Topic(
    id="tensordict/06",
    title="Functional calls, vmap, compile and sharing between processes",
    summary=(
        "Module parameters as a TensorDict (from_module, to_module, TensorDictParams), "
        "gradients with torch.func, stacked weights run with torch.vmap and functional_vmap, "
        "an EnsembleModule trained to show disagreement away from the data, torch.compile "
        "and torch.export of tensordict modules, the prototype FX tracer, and sharing "
        "tensordicts with spawned processes through shared memory, memory-mapped files "
        "and TensorDict.map."
    ),
    requires=("lib:tensordict",),
    apis=(
        Api(f"{_TD}.from_module"),
        Api(f"{_TD}.to_module"),
        Api(f"{_TD}.from_modules"),
        Api("tensordict.from_modules"),
        Api(f"{_TD}.detach"),
        Api(f"{_TD}.data"),
        Api("tensordict.nn.TensorDictParams"),
        Api("tensordict.nn.EnsembleModule"),
        Api("tensordict.nn.functional_vmap"),
        Api("torch.vmap"),
        Api("torch.func.grad"),
        Api("torch.compile"),
        Api("torch.compiler.reset"),
        Api("torch.export.export"),
        Api("torch.export.Dim"),
        Api("tensordict.prototype.symbolic_trace", stability="prototype"),
        Api("tensordict.prototype.fx.TDGraphModule", stability="prototype"),
        Api(f"{_TD}.share_memory_"),
        Api(f"{_TD}.is_shared"),
        Api(f"{_TD}.memmap_"),
        Api(f"{_TD}.load_memmap"),
        Api(f"{_TD}.map"),
    ),
    docs=(
        "https://docs.pytorch.org/tensordict/stable/tutorials/tensordict_module_functional.html",
        "https://docs.pytorch.org/tensordict/stable/tutorials/export.html",
        "https://docs.pytorch.org/tensordict/stable/fx.html",
        "https://docs.pytorch.org/docs/2.15/func.html",
    ),
)


def _mlp(hidden: int = 8) -> nn.Module:
    return nn.Sequential(nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, 1))


# ---------------------------------------------------------------------------
# Worker functions for the process demos.
#
# They live at the top level of this module because spawned processes (the
# only start method on Windows and macOS) receive them by pickling, which
# refers to a function by its importable name.
# ---------------------------------------------------------------------------


def _fill_shared(shared: Any, rank: int) -> None:
    """Write into row `rank` of a TensorDict in shared memory."""
    shared["value"][rank] = float(rank + 1) * 10
    shared["pid"][rank] = os.getpid()


def _fill_memmap(prefix: str, rank: int) -> None:
    """Open a memory-mapped TensorDict by path and write into row `rank`.

    Only the path crosses the process boundary; the data stays in the files.
    """
    data = tensordict.TensorDict.load_memmap(prefix, mode="r+")
    data["value"][rank] = float(rank + 1) * 100
    data["pid"][rank] = os.getpid()


def _square_chunk(chunk: Any) -> Any:
    """What TensorDict.map runs on each chunk, in a worker process."""
    return chunk.set("y", chunk["x"] ** 2).set(
        "pid", torch.full(chunk.batch_size, os.getpid(), dtype=torch.int64)
    )


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------


@demo("Parameters as a TensorDict: from_module and to_module")
def functional_calls(seed: int = 0) -> dict[str, Any]:
    """from_module reads a module's parameters into a TensorDict; to_module puts others in.

    Used as a context manager, to_module swaps the weights for the block and
    restores them afterwards: one network object can run with any number of
    weight sets (a target network, an ensemble member, a perturbed copy).
    Because the parameters are one TensorDict, torch.func.grad can return
    gradients with the same structure.
    """
    torch.manual_seed(seed)
    net = _mlp()
    x, y = torch.randn(16, 2), torch.randn(16, 1)
    params = tensordict.TensorDict.from_module(net)
    zeros = params.apply(torch.zeros_like)
    with torch.no_grad():
        with zeros.to_module(net):
            inside = float(net(x).abs().sum())
        after = float(net(x).abs().sum())

    def loss(p: Any) -> torch.Tensor:
        with p.to_module(net):
            return ((net(x) - y) ** 2).mean()

    # detach(): torch.func.grad differentiates with respect to its input and
    # must not also see the parameters' own autograd history.
    grads = torch.func.grad(loss)(params.detach())
    loss(params).backward()
    # return_swap=True returns the weights that were in the module, so the
    # swap can be undone later by calling to_module with them.
    old = zeros.to_module(net, return_swap=True)
    with torch.no_grad():
        swapped = float(net(x).abs().sum())
        old.to_module(net)
        restored = round(float(net(x).abs().sum()), 4)
    return {
        "from_module(net)": repr(params),
        "output with zero weights (inside the with block)": inside,
        "output after the block (weights restored)": round(after, 4),
        "torch.func.grad(loss)(params) type": type(grads).__name__,
        "grad keys": [".".join(k) for k in grads.keys(True, True)],
        # The keys of the gradient TensorDict are the parameter names, split at dots.
        "func.grad equals autograd .grad": all(
            torch.allclose(grads[tuple(name.split("."))], p.grad)
            for name, p in net.named_parameters()
        ),
        "output after to_module(return_swap=True)": swapped,
        "output after putting the old weights back": restored,
    }


@demo("TensorDictParams: a TensorDict that a Module registers")
def params_module() -> dict[str, Any]:
    """A plain TensorDict attribute is invisible to parameters(), state_dict() and to().

    TensorDictParams registers its leaves, so an optimizer trains them and a
    checkpoint saves them. With no_convert=True they are registered as
    buffers instead: right for a target network that is copied, not trained.
    """

    class Agent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.online = nn.Linear(2, 1)
            # A frozen copy of the online weights, saved with the agent.
            target = tensordict.TensorDict.from_module(self.online).detach().clone()
            self.target = tdn.TensorDictParams(target, no_convert=True)
            self.plain = tensordict.TensorDict.from_module(self.online).detach().clone()

    agent = Agent()
    stacked = tensordict.from_modules(nn.Linear(2, 1), nn.Linear(2, 1), as_module=True)
    return {
        "named_parameters()": [n for n, _ in agent.named_parameters()],
        "named_buffers()": [n for n, _ in agent.named_buffers()],
        "state_dict() keys": list(agent.state_dict()),
        "the plain TensorDict attribute appears": any("plain" in k for k in agent.state_dict()),
        "from_modules(..., as_module=True)": (
            type(stacked).__name__,
            list(stacked.batch_size),
            [n for n, _ in stacked.named_parameters()],
        ),
    }


@demo("Stacked weights and torch.vmap")
def vmapping(models: int = 8, batch: int = 32, seed: int = 0) -> dict[str, Any]:
    """Run many models of one architecture as one batched call.

    from_modules stacks their weights along a new batch dimension; torch.vmap
    maps a function that loads one weight set with to_module over it.
    functional_vmap does the same in one call. vmap also maps over the batch
    dimension of a TensorDict input.
    """
    torch.manual_seed(seed)
    nets = [_mlp() for _ in range(models)]
    template = _mlp()
    stacked = tensordict.from_modules(*nets)
    x = torch.randn(batch, 2)

    def run(p: Any, inputs: torch.Tensor) -> torch.Tensor:
        with p.to_module(template):
            return template(inputs)

    batched = torch.vmap(run, (0, None))
    with torch.no_grad():
        # The first vmap call pays a one-off setup cost; time the second.
        mapped = batched(stacked, x)
        start = time.perf_counter()
        looped = torch.stack([n(x) for n in nets])
        loop_ms = (time.perf_counter() - start) * 1e3
        start = time.perf_counter()
        mapped = batched(stacked, x)
        vmap_ms = (time.perf_counter() - start) * 1e3
    with torch.no_grad():
        fv = tdn.functional_vmap(template, params=stacked, args=(x,))
    # vmap over a TensorDict maps over its first batch dimension.
    rows = tensordict.TensorDict(a=torch.ones(3, 4), b=torch.arange(3.0), batch_size=[3])
    per_row = torch.vmap(lambda td: td["a"].sum() * td["b"])(rows)
    return {
        "stacked weights": repr(stacked),
        "vmap output shape": list(mapped.shape),
        "vmap equals a Python loop": bool(torch.allclose(mapped, looped, atol=1e-6)),
        "functional_vmap equals vmap": bool(torch.allclose(fv, mapped)),
        # vmap with to_module has a fixed cost per call (tens of ms on a CPU
        # here), so a loop over a few tiny models is faster. vmap pays off when
        # the work per model grows, and on an accelerator, where one batched
        # kernel replaces one launch per model.
        "milliseconds (loop, vmap)": (round(loop_ms, 3), round(vmap_ms, 3)),
        "vmap over a TensorDict's rows": per_row.tolist(),
    }


@dataclass
class EnsembleStep(Step):
    """A training step, plus every member's prediction on a grid every 25 steps (else None)."""

    curves: dict[str, Any] | None = None


@demo("Training an EnsembleModule", slow=True, fast={"steps": 20})
def train_ensemble(
    copies: int = 5, steps: int = 200, lr: float = 3e-2, seed: int = 0, writer: Any = None
) -> Iterator[EnsembleStep]:
    """Several independently initialised copies, trained together with one vmapped call.

    EnsembleModule stacks `copies` freshly initialised weight sets and runs
    them with torch.vmap, so every output gets a leading dimension of size
    `copies`. Trained on the same few points, the members agree where there
    is data and disagree away from it: their spread is a cheap estimate of
    the model's uncertainty.
    """
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    # Two clusters of points with a gap between them.
    x = torch.cat(
        [torch.rand(12, 1, generator=g) * 0.8 - 3.0, torch.rand(12, 1, generator=g) * 0.8 + 1.8]
    )
    data = tensordict.TensorDict(
        x=x, y=torch.sin(x) + 0.05 * torch.randn(24, 1, generator=g), batch_size=[24]
    )
    member = tdn.TensorDictModule(
        nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 1)),
        in_keys=["x"],
        out_keys=["y_hat"],
    )
    ensemble = tdn.EnsembleModule(member, num_copies=copies)
    # params_td holds the stacked copies; it is a TensorDictParams, so the
    # optimizer sees them. (parameters() would also list `member`'s own unused
    # weights, which would only waste optimizer state.)
    optimizer = torch.optim.Adam(ensemble.params_td.parameters(), lr=lr)
    grid = tensordict.TensorDict(x=torch.linspace(-4, 4, 120)[:, None], batch_size=[120])
    start = time.perf_counter()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        out = ensemble(data.clone())
        # y_hat is (copies, 24, 1): the target broadcasts over the copies.
        loss = ((out["y_hat"] - data["y"]) ** 2).mean()
        loss.backward()
        norm = grad_norm(ensemble.params_td.parameters())
        optimizer.step()
        curves = None
        if step == steps or step % 25 == 0:
            with torch.no_grad():
                pred = ensemble(grid.clone())["y_hat"][..., 0]
            curves = {
                "x": grid["x"][:, 0],
                "members": pred,
                "data_x": x[:, 0],
                "data_y": data["y"][:, 0],
            }
        record = EnsembleStep(
            step=step,
            loss=float(loss.detach()),
            lr=lr,
            grad_norm=norm,
            seconds=time.perf_counter() - start,
            curves=curves,
        )
        if writer is not None:
            writer.add_scalar("train/mse", record.loss, step)
        yield record
    if writer is not None:
        writer.flush()


@demo(
    "torch.compile and torch.export with tensordict modules", slow=True, fast={"backend": "eager"}
)
def compile_and_export(backend: str = "eager", batch: int = 5) -> dict[str, Any]:
    """TensorDicts are pytrees, so dynamo traces through them and export sees plain tensors.

    `backend="eager"` and `"aot_eager"` need no C++ compiler: they show that
    the graph is captured, not that it is faster. `"inductor"` generates C++
    for the CPU and needs a working compiler. torch.export of a
    TensorDictModule takes the in_keys as keyword tensors and returns the
    out_keys as a tuple, a form any runtime can consume.
    """
    if backend == "inductor":
        require("inductor")
    torch.manual_seed(0)
    seq = tdn.TensorDictSequential(
        tdn.TensorDictModule(nn.Linear(3, 4), in_keys=["obs"], out_keys=["hidden"]),
        tdn.TensorDictModule(nn.ReLU(), in_keys=["hidden"], out_keys=["action"]),
    )
    td = tensordict.TensorDict(obs=torch.randn(batch, 3), batch_size=[batch])
    out: dict[str, Any] = {}
    try:
        compiled = torch.compile(seq, backend=backend)
        start = time.perf_counter()
        result = compiled(td.clone())
        out["first call (compiles), ms"] = round((time.perf_counter() - start) * 1e3, 1)
        start = time.perf_counter()
        compiled(td.clone())
        out["second call, ms"] = round((time.perf_counter() - start) * 1e3, 3)
        out["compiled equals eager"] = bool(
            torch.allclose(result["action"], seq(td.clone())["action"])
        )

        # A function that takes a TensorDict compiles with fullgraph=True: no
        # graph breaks, the TensorDict is flattened into its tensors.
        @torch.compile(backend=backend, fullgraph=True)
        def total(data: Any) -> torch.Tensor:
            return (data["obs"] * 2).sum()

        out["fullgraph over a TensorDict argument"] = round(float(total(td)), 4)
    finally:
        # Compiled code is cached per process; reset so later demos start clean.
        torch.compiler.reset()
    batch_dim = torch.export.Dim("batch")
    exported = torch.export.export(
        seq, args=(), kwargs={"obs": td["obs"]}, dynamic_shapes={"obs": {0: batch_dim}}
    )
    runnable = exported.module()
    hidden, action = runnable(obs=torch.randn(batch + 2, 3))
    out["exported graph"] = exported.graph_module.code.strip()
    out["exported module on a new batch size: shapes"] = (list(hidden.shape), list(action.shape))
    return out


@demo("Prototype: symbolic_trace into an FX graph")
def fx_trace() -> dict[str, Any]:
    """symbolic_trace turns a TensorDictSequential into one torch.fx graph (prototype).

    The graph reads the in_keys, runs every module's ops in one flat
    program, and writes the out_keys: a form that FX passes can rewrite.
    Modules that wrap lambdas cannot be traced.
    """
    torch.manual_seed(0)
    seq = tdn.TensorDictSequential(
        tdn.TensorDictModule(nn.Linear(3, 4), in_keys=["x"], out_keys=["hidden"]),
        tdn.TensorDictModule(nn.ReLU(), in_keys=["hidden"], out_keys=["y"]),
    )
    # torch.fx traces each wrapped nn.Module symbolically; the key lookups
    # become getitem nodes on the input tensordict.
    graph_module = td_proto.symbolic_trace(seq)
    td = tensordict.TensorDict(x=torch.ones(2, 3), batch_size=[2])
    traced = graph_module(td.clone())
    out = {
        "type": type(graph_module).__name__,
        "is a TDGraphModule": isinstance(graph_module, td_proto.fx.TDGraphModule),
        "graph": str(graph_module.graph).strip(),
        "same result as the sequence": bool(torch.equal(traced["y"], seq(td.clone())["y"])),
    }
    try:
        td_proto.symbolic_trace(
            tdn.TensorDictModule(lambda x: x + 1, in_keys=["x"], out_keys=["y"])
        )
    except RuntimeError as err:
        out["tracing a lambda module"] = f"RuntimeError: {str(err).splitlines()[0][:120]}"
    return out


@demo("Sharing a TensorDict with spawned processes", slow=True, fast={"workers": 1})
def share_between_processes(method: str = "share_memory_", workers: int = 2) -> dict[str, Any]:
    """Three ways to let worker processes write results that the parent sees, without copies.

    share_memory_() moves every leaf into shared memory; the TensorDict
    passed to a spawned process is then a handle to the same memory.
    memmap_() puts the leaves in files; a worker only needs the path.
    TensorDict.map splits the batch into chunks and runs a function on them
    in a process pool. "spawn" is used everywhere so the demo behaves the
    same on Linux, macOS and Windows; every new process imports torch and
    tensordict first, which takes seconds and dominates the time shown.
    """
    ctx = multiprocessing.get_context("spawn")
    out: dict[str, Any] = {"method": method, "parent pid": os.getpid()}
    start = time.perf_counter()
    results = tensordict.TensorDict(
        value=torch.zeros(workers),
        pid=torch.zeros(workers, dtype=torch.int64),
        batch_size=[workers],
    )
    if method == "share_memory_":
        results.share_memory_()
        out["is_shared()"] = results.is_shared()
        procs = [ctx.Process(target=_fill_shared, args=(results, r)) for r in range(workers)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
    elif method == "memmap_":
        with tempfile.TemporaryDirectory() as tmp:
            prefix = str(Path(tmp) / "results")
            results.memmap_(prefix)
            procs = [ctx.Process(target=_fill_memmap, args=(prefix, r)) for r in range(workers)]
            for p in procs:
                p.start()
            for p in procs:
                p.join()
            # Copy out of the files before the folder is deleted.
            results = results.clone()
    else:
        data = tensordict.TensorDict(x=torch.arange(8.0), batch_size=[8])
        # A private generator makes the seeds of the pool's workers reproducible.
        results = data.map(
            _square_chunk,
            num_workers=workers,
            chunksize=max(1, 8 // workers),
            mp_start_method="spawn",
            generator=torch.Generator().manual_seed(0),
        )
        out["y = x ** 2"] = results["y"].tolist()
    if "value" in results:
        out["values written by the workers"] = results["value"].tolist()
    out["pids that wrote each row"] = results["pid"].tolist()
    out["distinct worker pids"] = len(set(results["pid"].tolist()))
    out["seconds (mostly process start-up)"] = round(time.perf_counter() - start, 2)
    return out
