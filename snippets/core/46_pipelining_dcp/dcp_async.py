"""async_save, Stateful objects, writer options, fsspec

From torch-tour core/46, Pipelining and distributed checkpoint. Runs on its own; needs torch.

Generated from src/torch_tour/core/t46_pipelining_dcp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import copy
import importlib
import importlib.metadata
import importlib.util
import multiprocessing
import multiprocessing.connection
import os
import pickle
import platform
import shutil
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import timedelta
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.checkpoint.stateful import Stateful


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


@dataclass(frozen=True)
class Capability:
    name: str
    ok: bool
    reason: str = ""  # why it is missing (empty when ok)
    fix: str = ""  # what the reader can do about it
    detail: str = ""  # what was found (version, path, device name)


_PROBES: dict[str, Callable[[], Capability]] = {}


def probe(name: str) -> Callable[[Callable[[], Capability]], Callable[[], Capability]]:
    def register(fn: Callable[[], Capability]) -> Callable[[], Capability]:
        _PROBES[name] = fn
        return fn

    return register


@cache
def capability(name: str) -> Capability:
    """Look up one capability. Results are cached: probes can be slow (compiling)."""
    if name.startswith("lib:"):
        return _library(name[4:])
    if name not in _PROBES:
        raise KeyError(f"unknown capability {name!r}; known: {sorted(_PROBES)}")
    return _PROBES[name]()


@probe("accelerator")
def _accelerator() -> Capability:
    if torch.accelerator.is_available():
        acc = torch.accelerator.current_accelerator()
        return Capability("accelerator", True, detail=str(acc))
    return Capability(
        "accelerator",
        False,
        "No accelerator (CUDA, MPS or XPU) is available, so this runs on CPU only.",
        "Install the 'cuda' extra on a machine with an NVIDIA GPU.",
    )


@probe("cuda")
def _cuda() -> Capability:
    if torch.cuda.is_available():
        return Capability("cuda", True, detail=torch.cuda.get_device_name(0))
    built = torch.backends.cuda.is_built()
    return Capability(
        "cuda",
        False,
        "CUDA is not available: "
        + ("no NVIDIA GPU or driver was found." if built else "this is a CPU-only build of torch."),
        "Run `uv sync --extra cuda` on a machine with an NVIDIA GPU.",
    )


@probe("multi_gpu")
def _multi_gpu() -> Capability:
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if count >= 2:
        return Capability("multi_gpu", True, detail=f"{count} GPUs")
    return Capability("multi_gpu", False, f"This needs two or more GPUs; found {count}.")


@probe("mps")
def _mps() -> Capability:
    if torch.backends.mps.is_available():
        return Capability("mps", True)
    return Capability("mps", False, "MPS needs Apple silicon and macOS 15 or newer.")


@probe("xpu")
def _xpu() -> Capability:
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return Capability("xpu", True)
    return Capability("xpu", False, "XPU needs an Intel GPU and the xpu build of torch.")


@probe("linux")
def _linux() -> Capability:
    if sys.platform == "linux":
        return Capability("linux", True)
    return Capability(
        "linux", False, f"This feature is Linux only; this machine runs {platform.system()}."
    )


@probe("not_windows")
def _not_windows() -> Capability:
    if sys.platform != "win32":
        return Capability("not_windows", True)
    return Capability("not_windows", False, "This feature is not supported on native Windows.")


@probe("compiler")
def _compiler() -> Capability:
    """A C++ compiler on PATH. torch.compile's CPU backend, AOTInductor and
    cpp_extension all shell out to one."""
    # On Windows torch wants MSVC's cl.exe, which is only on PATH inside a
    # "Developer PowerShell" or after running vcvars64.bat. clang-cl alone does
    # not count: cpp_extension looks for cl specifically (`where cl`).
    candidates = ["cl"] if sys.platform == "win32" else ["g++", "clang++", "c++"]
    override = os.environ.get("CXX")
    if override:
        candidates.insert(0, override)
    for name in candidates:
        path = shutil.which(name)
        if path:
            return Capability("compiler", True, detail=path)
    fix = (
        "Install Visual Studio Build Tools (C++ workload) and start from a "
        "Developer PowerShell so that cl.exe is on PATH."
        if sys.platform == "win32"
        else "Install g++ or clang++ (for example `sudo apt install g++`)."
    )
    return Capability("compiler", False, "No C++ compiler was found on PATH.", fix)


@probe("inductor")
def _inductor() -> Capability:
    """Can torch.compile's default backend really build and run code here?

    Finding a compiler is not enough (headers, the MSVC language pack and Triton
    can all be missing), so this compiles one tiny function and checks the result.
    """
    compiler = capability("compiler")
    if not compiler.ok:
        return Capability("inductor", False, compiler.reason, compiler.fix)
    try:
        compiled = torch.compile(lambda x: torch.sin(x) + 1)
        out = compiled(torch.zeros(4))
        if not torch.allclose(out, torch.ones(4)):
            raise RuntimeError("compiled function returned a wrong result")
    except Exception as err:  # any failure means "skip", not "crash"
        first_line = str(err).strip().splitlines()[0] if str(err).strip() else type(err).__name__
        return Capability(
            "inductor",
            False,
            f"torch.compile's inductor backend failed here: {first_line[:200]}",
            "The eager and aot_eager backends still work and are used instead.",
        )
    finally:
        torch.compiler.reset()
    return Capability("inductor", True, detail=compiler.detail)


@probe("triton")
def _triton() -> Capability:
    if importlib.util.find_spec("triton") is None:
        return Capability(
            "triton",
            False,
            "Triton is not installed. It ships for Linux only, so compiled GPU "
            "kernels are not available on native Windows or macOS.",
        )
    cuda = capability("cuda")
    if not cuda.ok:
        return Capability("triton", False, "Triton is installed but needs a GPU. " + cuda.reason)
    return Capability("triton", True)


@probe("ffmpeg")
def _ffmpeg() -> Capability:
    """FFmpeg for torchcodec's video and audio decoders.

    torchcodec loads FFmpeg's shared libraries, so the reliable test is to make
    torchcodec decode something; the `ffmpeg` executable is only a hint.
    """
    lib = capability("lib:torchcodec")
    if not lib.ok:
        return Capability("ffmpeg", False, lib.reason, lib.fix)
    fix = (
        "Install a 'shared' FFmpeg build (versions 4 to 9) and put its bin folder on PATH; "
        "on Windows: `winget install Gyan.FFmpeg.Shared`."
        if sys.platform == "win32"
        else "Install FFmpeg (for example `sudo apt install ffmpeg`)."
    )
    try:
        from torchcodec.decoders import AudioDecoder
        from torchcodec.encoders import AudioEncoder

        wav = AudioEncoder(torch.zeros(1, 800), sample_rate=8000).to_tensor(format="wav")
        AudioDecoder(wav).get_all_samples()
    except Exception as err:
        first_line = str(err).strip().splitlines()[0] if str(err).strip() else type(err).__name__
        return Capability(
            "ffmpeg", False, f"torchcodec could not load FFmpeg: {first_line[:200]}", fix
        )
    return Capability("ffmpeg", True, detail=shutil.which("ffmpeg") or "shared libraries found")


@probe("gloo")
def _gloo() -> Capability:
    if torch.distributed.is_available() and torch.distributed.is_gloo_available():
        return Capability("gloo", True)
    return Capability(
        "gloo", False, "This build of torch has no gloo backend for torch.distributed."
    )


@probe("nccl")
def _nccl() -> Capability:
    if (
        torch.distributed.is_available()
        and torch.distributed.is_nccl_available()
        and torch.cuda.is_available()
    ):
        return Capability("nccl", True)
    why = (
        "NCCL is not built for Windows."
        if sys.platform == "win32"
        else "NCCL needs a CUDA build of torch and at least one NVIDIA GPU."
    )
    return Capability("nccl", False, why, "The gloo backend is used instead where possible.")


@probe("rpc")
def _rpc() -> Capability:
    try:
        from torch.distributed import rpc

        if rpc.is_available():
            return Capability("rpc", True)
    except Exception:
        pass
    return Capability(
        "rpc",
        False,
        "torch.distributed.rpc is not available in this build (it is not built for Windows).",
    )


@probe("valgrind")
def _valgrind() -> Capability:
    if sys.platform == "linux" and shutil.which("valgrind"):
        return Capability("valgrind", True)
    return Capability(
        "valgrind", False, "Callgrind instruction counts need Linux with valgrind installed."
    )


# import name -> (extra to install, note shown when it cannot be installed here)
_EXTRAS: dict[str, tuple[str, str]] = {
    "torchvision": ("vision", ""),
    "torchaudio": ("audio", ""),
    "torchcodec": ("codec", ""),
    "torchdata": ("data", ""),
    "torchao": ("ao", ""),
    "tensordict": ("tensordict", ""),
    "torchrl": ("rl", ""),
    "torchrec": ("rec", "torchrec depends on fbgemm-gpu, which only ships Linux wheels."),
    "executorch": ("executorch", ""),
    "captum": ("captum", ""),
    "opacus": ("opacus", ""),
    "sklearn": ("captum", ""),
    "hydra": ("rl", ""),
    "onnx": ("onnx", ""),
    "onnxscript": ("onnx", ""),
    "onnxruntime": ("onnx", ""),
}


def _library(name: str) -> Capability:
    root = name.split(".")[0]
    extra, note = _EXTRAS.get(root, ("", ""))
    try:
        found = importlib.util.find_spec(root) is not None
    except (ImportError, ValueError):
        found = False
    if found:
        return Capability(f"lib:{name}", True)
    if note and sys.platform != "linux":
        return Capability(f"lib:{name}", False, f"{root} is not available on this platform. {note}")
    fix = (
        f"Install it with `uv sync --extra {extra}` (keep your cpu or cuda extra)."
        if extra
        else f"Install {root}."
    )
    return Capability(f"lib:{name}", False, f"The optional library {root} is not installed.", fix)


class _Missing:
    """Stands in for an optional module that is not installed.

    Topic modules import their library at the top like any other code. When the
    library is absent, attribute access raises `Unavailable` instead of the module
    import raising ImportError, so the topic can still be listed and explained.
    """

    def __init__(self, cap: Capability) -> None:
        object.__setattr__(self, "_cap", cap)

    def __getattr__(self, attr: str) -> Any:
        cap: Capability = object.__getattribute__(self, "_cap")
        raise Unavailable(cap.reason, cap.fix)

    def __bool__(self) -> bool:
        return False


def optional_import(name: str) -> ModuleType:
    """Import an optional library, or return a placeholder that explains itself on use."""
    cap = capability(f"lib:{name}")
    if not cap.ok:
        return _Missing(cap)  # type: ignore[return-value]
    try:
        return importlib.import_module(name)
    except Exception as err:  # installed but broken (ABI mismatch, missing system library)
        first_line = str(err).strip().splitlines()[0] if str(err).strip() else type(err).__name__
        return _Missing(
            Capability(
                f"lib:{name}",
                False,
                f"{name} is installed but failed to import: {first_line[:200]}",
            )
        )  # type: ignore[return-value]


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


def _blocks(count: int, width: int = 4) -> nn.Sequential:
    """`count` Linear+Tanh blocks with weights that depend only on their position."""
    generator = torch.Generator().manual_seed(0)
    model = nn.Sequential(
        *[nn.Sequential(nn.Linear(width, width), nn.Tanh()) for _ in range(count)]
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.6)
    return model


def _data(batch: int, width: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(batch, width, generator=generator)
    return x, torch.randn(batch, width, generator=generator)


class TrainState(Stateful):
    """Model and optimizer behind the Stateful protocol.

    DCP calls state_dict() when saving and load_state_dict() when loading, so
    the conversion to and from parallelism-independent keys lives in one place.
    """

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
        self.model, self.optimizer = model, optimizer

    def state_dict(self) -> dict[str, Any]:
        model_state, optimizer_state = get_state_dict(self.model, self.optimizer)
        return {"model": model_state, "optim": optimizer_state}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        set_state_dict(
            self.model,
            self.optimizer,
            model_state_dict=state_dict["model"],
            optim_state_dict=state_dict["optim"],
        )


def _train_step(model: nn.Module, optimizer: torch.optim.Optimizer, seed: int) -> None:
    x, y = _data(8)
    optimizer.zero_grad()
    nn.functional.mse_loss(model(x * seed), y).backward()
    optimizer.step()


def dcp_async_worker(rank: int, world_size: int, folder: str) -> dict[str, Any]:
    """Checkpoint asynchronously while training goes on; then restore."""
    model = _blocks(2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    _train_step(model, optimizer, seed=1)
    state = TrainState(model, optimizer)
    snapshot = copy.deepcopy(model.state_dict())
    # async_save first copies ("stages") the state to CPU memory, then writes
    # the files in a background thread. The next step may change the model
    # right away: the checkpoint holds the values from the moment of the call.
    future = dcp.async_save({"train": state}, checkpoint_id=str(Path(folder) / "async"))
    _train_step(model, optimizer, seed=2)
    metadata = future.result(timeout=_TIMEOUT)
    out: dict[str, Any] = {
        "async_save returned": type(future).__name__,
        "keys in checkpoint": sorted(metadata.state_dict_metadata)[:6],
    }
    moved = copy.deepcopy(model.state_dict())
    dcp.load({"train": state}, checkpoint_id=str(Path(folder) / "async"))
    out["restored = state at async_save call"] = all(
        torch.equal(v, snapshot[k]) for k, v in model.state_dict().items()
    )
    out["state after the overlapped step differed"] = any(
        not torch.equal(v, snapshot[k]) for k, v in moved.items()
    )
    out["Adam step restored"] = int(optimizer.state_dict()["state"][0]["step"])

    # The writer's options control the files: one file per thread and rank.
    writer = dcp.FileSystemWriter(
        str(Path(folder) / "threads"), single_file_per_rank=False, thread_count=2
    )
    dcp.save({"model": model.state_dict()}, storage_writer=writer)
    dist.barrier()
    out["files with single_file_per_rank=False"] = sorted(os.listdir(Path(folder) / "threads"))

    fsspec = optional_import("fsspec")
    if fsspec:
        # The same checkpoint through fsspec: any filesystem fsspec knows
        # (s3://, gs://, memory://, ...) works; file:// keeps it local here.
        url = (Path(folder) / "fsspec").as_uri()
        dcp.save({"model": model.state_dict()}, storage_writer=dcp.FsspecWriter(url))
        target = {"model": _blocks(2, width=4).state_dict()}
        dcp.load(target, storage_reader=dcp.FsspecReader(url))
        out["FsspecWriter/FsspecReader round trip"] = all(
            torch.equal(v, model.state_dict()[k]) for k, v in target["model"].items()
        )
    else:
        out["FsspecWriter/FsspecReader round trip"] = "skipped: fsspec is not installed"
    return out


def dcp_async(world_size: int = 2) -> list[dict[str, Any]]:
    """Save model and optimizer through a Stateful wrapper in the background,
    keep training meanwhile, and restore; then look at writer options."""
    with tempfile.TemporaryDirectory() as tmp:
        # Same folder for all ranks: each rank writes its own files into it.
        per_rank = launch(dcp_async_worker, world_size, (tmp,), timeout=_TIMEOUT)
    return [{"rank": rank, **facts} for rank, facts in enumerate(per_rank)]


if __name__ == "__main__":
    from pprint import pprint

    pprint(dcp_async())
