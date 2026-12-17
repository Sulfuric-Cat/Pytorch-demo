"""core/13 · Serialization and interop.

Training runs end, crash and get resumed; models are shared with people who
should not have to trust you. `torch.save` writes a ZIP archive of pickled
structure plus raw tensor bytes, and `torch.load` by default only rebuilds
tensors and a short list of safe types, so that opening a file cannot run
code. Inside one process, DLPack and the NumPy bridge pass tensors to other
libraries without copying, which is fast and also means both sides see writes.

Docs: https://docs.pytorch.org/docs/2.15/notes/serialization.html
      https://docs.pytorch.org/docs/2.15/generated/torch.save.html
      https://docs.pytorch.org/docs/2.15/generated/torch.load.html
      https://docs.pytorch.org/docs/2.15/dlpack.html
"""

from __future__ import annotations

import collections
import enum
import io
import mmap
import os
import struct
import tempfile
import time
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils import dlpack

from torch_tour.env import missing
from torch_tour.registry import Api, Topic, demo

SER = torch.serialization

# Python's mmap module has no MAP_PRIVATE on Windows, and torch's default mmap
# option there is None. Comparing against this works on both.
_MAP_PRIVATE = getattr(mmap, "MAP_PRIVATE", None)

TOPIC = Topic(
    id="core/13",
    title="Serialization and interop",
    summary=(
        "torch.save / torch.load and the checkpoint file format, what weights_only=True "
        "accepts and how to allowlist more, state_dict / load_state_dict, a resumable "
        "checkpoint, mmap and map_location, the serialization helpers, and zero-copy "
        "exchange with NumPy through DLPack and __array__."
    ),
    apis=(
        Api("torch.save"),
        Api("torch.load"),
        Api("torch.serialization.add_safe_globals"),
        Api("torch.serialization.safe_globals"),
        Api("torch.serialization.get_safe_globals"),
        Api("torch.serialization.clear_safe_globals"),
        Api("torch.serialization.get_unsafe_globals_in_checkpoint"),
        Api("torch.serialization.get_default_mmap_options"),
        Api("torch.serialization.set_default_mmap_options"),
        Api("torch.serialization.default_restore_location"),
        # The docs mark skip_data as an early prototype.
        Api("torch.serialization.skip_data", stability="prototype"),
        Api("torch.serialization.get_crc32_options"),
        Api("torch.serialization.set_crc32_options"),
        Api("torch.serialization.get_default_load_endianness"),
        Api("torch.serialization.set_default_load_endianness"),
        Api("torch.serialization.check_module_version_greater_or_equal"),
        Api("torch.nn.Module.state_dict"),
        Api("torch.nn.Module.load_state_dict"),
        Api("torch.nn.Module.register_buffer"),
        Api("torch.optim.Optimizer.state_dict"),
        Api("torch.optim.Optimizer.load_state_dict"),
        Api("torch.get_rng_state"),
        Api("torch.set_rng_state"),
        Api("torch.random.fork_rng"),
        Api("torch.from_dlpack"),
        Api("torch.utils.dlpack.from_dlpack"),
        Api("torch.utils.dlpack.to_dlpack"),
        Api("torch.utils.dlpack.ReadOnlyTensorWrapper"),
        Api("torch.Tensor.__dlpack__"),
        Api("torch.Tensor.__dlpack_device__"),
        Api("torch.Tensor.numpy"),
        Api("torch.from_numpy"),
        Api("torch.as_tensor"),
        Api("torch.Tensor.__array__"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/notes/serialization.html",
        "https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html",
        "https://docs.pytorch.org/docs/2.15/dlpack.html",
        "https://dmlc.github.io/dlpack/latest/",
    ),
)


@dataclass
class RunConfig:
    """A custom class stored in a checkpoint; weights_only=True refuses it until allowlisted."""

    lr: float = 0.1
    epochs: int = 3


class Phase(enum.Enum):
    TRAIN = "train"
    EVAL = "eval"


def _save_bytes(obj: Any) -> io.BytesIO:
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    buffer.seek(0)
    return buffer


def _error(err: Exception, limit: int = 110) -> str:
    """The first line of an error message, prefixed with its type."""
    first = str(err).strip().splitlines()[0] if str(err).strip() else ""
    return f"{type(err).__name__}: {first[:limit]}"


# ---------------------------------------------------------------------------
# torch.save and torch.load
# ---------------------------------------------------------------------------


@demo("torch.save / torch.load and the file format")
def save_and_load(length: int = 1000) -> dict[str, Any]:
    """Save a dict of tensors to a file and to memory, and look inside the archive.

    A checkpoint is an uncompressed ZIP file: `data.pkl` holds the pickled
    structure, `data/<n>` the raw bytes of each storage, `byteorder` and
    `version` let a later reader interpret them.
    """
    obj = {
        "weights": torch.arange(length, dtype=torch.float32),
        "counts": torch.arange(4, dtype=torch.int64),
        "note": "any picklable Python value is allowed next to tensors",
    }
    with tempfile.TemporaryDirectory() as folder:
        # .pt and .pth are conventions only; the format is the same.
        path = Path(folder) / "checkpoint.pt"
        torch.save(obj, path)
        loaded = torch.load(path)
        file_bytes = path.stat().st_size
        with zipfile.ZipFile(path) as archive:
            raw = path.read_bytes()
            rows = []
            for info in archive.infolist():
                # Where the record's bytes start: after the 30-byte local
                # header, the file name and the extra field (used as padding).
                name_len, extra_len = struct.unpack(
                    "<HH", raw[info.header_offset + 26 : info.header_offset + 30]
                )
                start = info.header_offset + 30 + name_len + extra_len
                rows.append(
                    {
                        "record": info.filename,
                        "bytes": info.file_size,
                        "data starts at": start,
                        "64-byte aligned": start % 64 == 0,
                        "compressed": info.compress_type != zipfile.ZIP_STORED,
                    }
                )
            byteorder = archive.read(
                next(n for n in archive.namelist() if n.endswith("/byteorder"))
            )

    # Any binary file-like object works: BytesIO for memory, sockets, buffers.
    buffer = _save_bytes(obj)
    from_memory = torch.load(buffer)
    return {
        "records": rows,
        "facts": {
            "file size (bytes)": file_bytes,
            "tensor bytes inside": length * 4 + 4 * 8,
            "byteorder record": byteorder.decode(),
            "loaded keys": list(loaded),
            "weights equal after load": bool(torch.equal(loaded["weights"], obj["weights"])),
            "dtypes kept": [str(loaded[k].dtype) for k in ("weights", "counts")],
            "BytesIO round trip equal": bool(torch.equal(from_memory["counts"], obj["counts"])),
            "BytesIO archive size": buffer.getbuffer().nbytes,
        },
    }


@demo("Views and shared storage in a checkpoint")
def views_and_storage(total: int = 1000, view_length: int = 5) -> dict[str, Any]:
    """`torch.save` writes storages, not tensors, and keeps view relationships.

    Saving a big tensor together with a view of it writes the storage once,
    and after loading the two still share memory. Saving the small view
    alone still writes the whole storage behind it; `clone()` first if the
    rest is not wanted.
    """
    big = torch.arange(float(total))
    # A view: no memory of its own, a window into big's storage from element 10.
    small = big[10 : 10 + view_length]
    both = torch.load(_save_bytes({"big": big, "small": small}))
    sizes = {
        "big tensor": _save_bytes(big).getbuffer().nbytes,
        "small view": _save_bytes(small).getbuffer().nbytes,
        # clone() gives the view a storage of exactly its own size.
        "small view .clone()": _save_bytes(small.clone()).getbuffer().nbytes,
        "big + small view together": _save_bytes({"big": big, "small": small}).getbuffer().nbytes,
    }
    loaded_view = torch.load(_save_bytes(small))
    # Written after loading: if the view relationship survived, small sees it.
    both["big"][10] = -1.0
    return {
        "file sizes (bytes)": sizes,
        "facts": {
            "loaded small shares big's storage": both["small"].untyped_storage().data_ptr()
            == both["big"].untyped_storage().data_ptr(),
            "loaded small.storage_offset()": both["small"].storage_offset(),
            "loaded small[0] after loaded big[10] = -1": float(both["small"][0]),
            "storage bytes behind a reloaded small view": loaded_view.untyped_storage().nbytes(),
            "storage bytes it needs": view_length * 4,
        },
    }


def _unsafe(obj: Any) -> list[str]:
    return SER.get_unsafe_globals_in_checkpoint(_save_bytes(obj))


@demo("What weights_only=True accepts")
def weights_only_table() -> list[dict[str, Any]]:
    """Save one object of each kind and load it back with the default `weights_only=True`.

    Since 2.6 the default unpickler only rebuilds tensors, containers and
    primitive types and never imports anything. Everything else must be
    allowlisted (next demo) or loaded with `weights_only=False`, which runs
    arbitrary pickle code: only for files you trust. In 2.15 nested tensors
    were taken off the default allowlist.
    """
    with warnings.catch_warnings():
        # Strided nested tensors and MaskedTensor warn that they are prototypes,
        # sparse CSR that it is beta, and loading sparse tensors that their
        # indices are being validated (a safety check of weights_only=True).
        warnings.filterwarnings("ignore", message=".*prototype stage.*")
        warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta.*")
        warnings.filterwarnings("ignore", message=".*Validating sparse tensor invariants.*")
        cases: dict[str, Any] = {
            "tensor, dict, list, tuple": {"w": torch.ones(2), "list": [1, (2, 3)]},
            "OrderedDict (a state_dict)": collections.OrderedDict(a=torch.ones(1)),
            "int, float, complex, str, bytes, None, bool, set": (
                1,
                2.0,
                1j,
                "s",
                b"b",
                None,
                True,
                {1},
            ),
            "torch.dtype, torch.device, torch.Size": (
                torch.float16,
                torch.device("cpu"),
                torch.Size([2]),
            ),
            "nn.Parameter": nn.Parameter(torch.ones(2)),
            "bfloat16, float8, complex64, uint16 tensors": (
                torch.ones(1, dtype=torch.bfloat16),
                torch.ones(1, dtype=torch.float8_e4m3fn),
                torch.ones(1, dtype=torch.complex64),
                torch.ones(1, dtype=torch.uint16),
            ),
            "sparse COO and CSR tensors": (torch.eye(2).to_sparse(), torch.eye(2).to_sparse_csr()),
            "slice, range": (slice(1, 2), range(3)),
            "nested tensor, jagged layout": torch.nested.nested_tensor(
                [torch.ones(2), torch.ones(3)], layout=torch.jagged
            ),
            "nested tensor, strided layout": torch.nested.nested_tensor(
                [torch.ones(2), torch.ones(3)]
            ),
            "MaskedTensor": torch.masked.masked_tensor(torch.ones(2), torch.tensor([True, False])),
            "numpy array": np.ones(2),
            "dataclass instance": RunConfig(),
            "Enum member": Phase.TRAIN,
            "whole nn.Module": nn.Linear(2, 2),
            "a function": torch.relu,
        }
        rows = []
        for kind, obj in cases.items():
            try:
                torch.load(_save_bytes(obj))
                result = "loads"
            except Exception as err:  # the unpickler raises pickle.UnpicklingError
                result = type(err).__name__
            rows.append(
                {
                    "object": kind,
                    "weights_only=True": result,
                    "get_unsafe_globals_in_checkpoint": ", ".join(_unsafe(obj)) or "(none)",
                }
            )
    return rows


@demo("Allowlisting classes: add_safe_globals and safe_globals")
def safe_globals_demo(lr: float = 0.05) -> dict[str, Any]:
    """Load a checkpoint that contains a custom class, without turning safety off.

    Check what the file needs with `get_unsafe_globals_in_checkpoint`, then
    allow exactly those classes, for one load (`safe_globals` context) or for
    the rest of the process (`add_safe_globals`). The demo restores the
    process-wide list at the end, so it leaves no global change behind.
    """
    checkpoint = {"weights": torch.ones(3), "config": RunConfig(lr=lr), "phase": Phase.EVAL}
    out: dict[str, Any] = {"needs": _unsafe(checkpoint)}
    try:
        torch.load(_save_bytes(checkpoint))
    except Exception as err:
        message = str(err)
        out["default load"] = _error(err, 60)
        # The error names the class and suggests the fix.
        out["error suggests add_safe_globals"] = "add_safe_globals" in message

    # Scoped: the classes are allowed inside the with block only.
    with SER.safe_globals([RunConfig, Phase]):
        loaded = torch.load(_save_bytes(checkpoint))
        inside = SER.get_safe_globals()
    out["loaded config"] = repr(loaded["config"])
    out["loaded phase"] = repr(loaded["phase"])
    # Other libraries add entries too (torch.distributed adds its DTensor
    # types), so look for ours rather than at the whole list.
    out["RunConfig in get_safe_globals(): inside / after the with block"] = (
        RunConfig in inside,
        RunConfig in SER.get_safe_globals(),
    )

    # Process-wide: keep what was there before and put it back afterwards.
    before = SER.get_safe_globals()
    try:
        SER.add_safe_globals([RunConfig, Phase])
        out["after add_safe_globals: load works"] = isinstance(
            torch.load(_save_bytes(checkpoint))["config"], RunConfig
        )
    finally:
        # clear_safe_globals removes every user-added entry; re-add the old ones.
        SER.clear_safe_globals()
        SER.add_safe_globals(before)
    # Compared as sets: the list order is not guaranteed.
    out["list restored"] = set(SER.get_safe_globals()) == set(before)

    # The trusted-file escape hatch: full pickle, can execute code from the file.
    out["weights_only=False"] = repr(
        torch.load(_save_bytes(checkpoint), weights_only=False)["config"]
    )
    # Two environment variables override the default for code you cannot edit:
    # TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 forces True everywhere, and
    # TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 makes calls that do not pass it use False.
    for name in ("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"):
        out[f"{name} in this environment"] = os.environ.get(name, "(not set)")
    return out


# ---------------------------------------------------------------------------
# Modules, optimizers, checkpoints
# ---------------------------------------------------------------------------


class _Net(nn.Module):
    def __init__(self, batchnorm: bool = True) -> None:
        super().__init__()
        # BatchNorm adds running statistics (buffers) to the state. The
        # training demo leaves it out: on a busy CPU each tiny call is slow.
        norm = nn.BatchNorm1d(8) if batchnorm else nn.Identity()
        self.body = nn.Sequential(nn.Linear(3, 8), norm, nn.ReLU(), nn.Dropout(0.2))
        self.head = nn.Linear(8, 1)
        # A buffer is state that is not trained: it is saved in the state_dict.
        self.register_buffer("seen", torch.zeros((), dtype=torch.int64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen += x.shape[0]
        return self.head(self.body(x))


@demo("state_dict and load_state_dict")
def module_state() -> dict[str, Any]:
    """What a state_dict contains, and the ways loading it can go.

    Saving `model.state_dict()` instead of the model object is the
    recommended form: it is plain tensors in an OrderedDict, loads with
    `weights_only=True`, and does not depend on the class still living at
    the same import path.
    """
    model = _Net()
    # A non-persistent buffer follows .to() like any buffer but is left out of
    # the state_dict: for caches that can be recomputed.
    model.register_buffer("scratch", torch.zeros(4), persistent=False)
    sd = model.state_dict()
    out: dict[str, Any] = {
        "keys": list(sd),
        "non-persistent buffer 'scratch' included": "scratch" in sd,
        # The values are detached references to the live parameters.
        "sd['head.weight'] shares memory with the parameter": sd["head.weight"].data_ptr()
        == model.head.weight.data_ptr(),
        "sd['head.weight'].requires_grad": sd["head.weight"].requires_grad,
        "whole module, weights_only load": _error(_try_load(model), 40),
        "globals a whole-module file needs": _unsafe(model),
    }

    # Loading copies values into the existing parameters, in place.
    target = _Net()
    before = target.head.weight
    target.load_state_dict(sd)
    out["after load: same Parameter object"] = target.head.weight is before
    out["after load: values equal"] = bool(torch.equal(target.head.weight, model.head.weight))

    # strict=True (default) refuses missing or extra keys; strict=False reports them.
    partial = {k: v for k, v in sd.items() if not k.startswith("head.")} | {"extra": torch.ones(1)}
    try:
        _Net().load_state_dict(partial)
    except RuntimeError as err:
        out["strict load of a partial dict"] = _error(err, 50)
    result = _Net().load_state_dict(partial, strict=False)
    out["strict=False: missing_keys"] = result.missing_keys
    out["strict=False: unexpected_keys"] = result.unexpected_keys
    try:
        nn.Linear(8, 2).load_state_dict({"weight": torch.ones(1, 8), "bias": torch.ones(1)})
    except RuntimeError as err:
        out["shape mismatch"] = str(err).splitlines()[1].strip()[:80]

    # A model built on the meta device has no memory. Copying into it is a
    # no-op (with a warning); assign=True puts the loaded tensors in instead.
    with torch.device("meta"):
        empty = _Net()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*")
        empty.load_state_dict(sd)
    out["meta model, plain load: device"] = str(empty.head.weight.device)
    empty.load_state_dict(sd, assign=True)
    out["meta model, assign=True: device"] = str(empty.head.weight.device)
    out["assign=True keeps nn.Parameter and requires_grad"] = (
        isinstance(empty.head.weight, nn.Parameter) and empty.head.weight.requires_grad
    )
    out["assign=True uses the loaded tensor's memory"] = (
        empty.head.weight.data_ptr() == sd["head.weight"].data_ptr()
    )
    return out


def _try_load(obj: Any) -> Exception:
    try:
        torch.load(_save_bytes(obj))
    except Exception as err:
        return err
    return RuntimeError("loaded")


def _batches(seed: int, count: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(count):
        x = torch.randn(32, 3, generator=g)
        out.append((x, (x[:, :1] - x[:, 1:2] * x[:, 2:]).tanh()))
    return out


def _train(model: nn.Module, opt: torch.optim.Optimizer, batches: list) -> list[float]:
    losses = []
    for x, y in batches:
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


@demo("A checkpoint you can resume from", fast={"steps_before": 10, "steps_after": 10})
def checkpoint_resume(
    steps_before: int = 30, steps_after: int = 30, seed: int = 0
) -> dict[str, Any]:
    """Train, save a checkpoint, keep training; then resume from the file and compare.

    Resuming reproduces the uninterrupted run exactly only if the checkpoint
    holds everything the next steps depend on: parameters and buffers, the
    optimizer's moment estimates and step counts, and the random state (the
    model uses dropout).
    """
    batches = _batches(seed, steps_before + steps_after)
    # fork_rng restores the global generator on exit: the demo seeds it and
    # later rewinds it with set_rng_state, and neither may leak out.
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = _Net(batchnorm=False)
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        first = _train(model, opt, batches[:steps_before])
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "step": steps_before,
            "rng": torch.get_rng_state(),
        }
        buffer = _save_bytes(checkpoint)
        uninterrupted = _train(model, opt, batches[steps_before:])

        # A new process would start here: fresh objects, state from the file.
        state = torch.load(buffer)
        resumed_model = _Net(batchnorm=False)
        resumed_opt = torch.optim.Adam(resumed_model.parameters(), lr=0.01)
        resumed_model.load_state_dict(state["model"])
        resumed_opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        resumed = _train(resumed_model, resumed_opt, batches[state["step"] :])

        # Without the optimizer state Adam restarts its moment estimates.
        fresh_model = _Net(batchnorm=False)
        fresh_model.load_state_dict(state["model"])
        torch.set_rng_state(state["rng"])
        restarted = _train(
            fresh_model, torch.optim.Adam(fresh_model.parameters(), lr=0.01), batches[steps_before:]
        )

    opt_state = state["optimizer"]
    first_param = opt_state["state"][0]
    return {
        "losses": {
            "uninterrupted": first + uninterrupted,
            "resumed from checkpoint": first + resumed,
            "resumed without optimizer state": first + restarted,
        },
        "facts": {
            "checkpoint keys": list(checkpoint),
            "checkpoint bytes": buffer.getbuffer().nbytes,
            "optimizer state_dict keys": list(opt_state),
            # Parameters are referred to by position, not by name.
            "optimizer state is keyed by": list(opt_state["state"])[:4],
            "per-parameter Adam state": list(first_param),
            "param_groups[0]['params']": opt_state["param_groups"][0]["params"],
            "resumed losses equal uninterrupted": resumed == uninterrupted,
            "final parameters equal": all(
                torch.equal(a, b)
                for a, b in zip(
                    model.state_dict().values(), resumed_model.state_dict().values(), strict=True
                )
            ),
            "buffer 'seen' after resume": int(resumed_model.seen),
        },
    }


# ---------------------------------------------------------------------------
# mmap, map_location and the serialization helpers
# ---------------------------------------------------------------------------


@demo("mmap=True and map_location", fast={"megabytes": 2})
def mmap_and_map_location(megabytes: int = 32) -> dict[str, Any]:
    """Load lazily from a memory-mapped file, and choose where storages land.

    With `mmap=True` the tensors point into the file's pages and data is
    read on first touch, so opening a large checkpoint is quick and only the
    parts you use take memory. Timings are noisy and only reported.
    """
    n = megabytes * 2**20 // 4
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "big.pt"
        torch.save({"w": torch.zeros(n), "b": torch.arange(4.0)}, path)
        out["file size (MB)"] = round(path.stat().st_size / 2**20, 2)

        start = time.perf_counter()
        eager = torch.load(path)
        out["torch.load (ms)"] = round(1000 * (time.perf_counter() - start), 2)
        start = time.perf_counter()
        lazy = torch.load(path, mmap=True)
        out["torch.load(mmap=True) (ms)"] = round(1000 * (time.perf_counter() - start), 2)
        out["values equal"] = bool(torch.equal(eager["b"], lazy["b"]))

        # The default MAP_PRIVATE is copy-on-write: edits stay in this process.
        out["get_default_mmap_options() is MAP_PRIVATE"] = (
            SER.get_default_mmap_options() == _MAP_PRIVATE
        )
        if _MAP_PRIVATE is not None:
            lazy["b"][0] = 42.0
            out["b[0] in the file after writing 42 through MAP_PRIVATE"] = float(
                torch.load(path)["b"][0]
            )
        del eager, lazy

        try:
            buffer = _save_bytes(torch.ones(2))
            torch.load(buffer, mmap=True)
        except ValueError as err:
            out["mmap=True with a BytesIO"] = _error(err)

        if missing("not_windows") is None:
            # MAP_SHARED writes through to the file. The CRC32 checksums in
            # the archive are not updated, so zip tools now see corruption.
            with SER.set_default_mmap_options(mmap.MAP_SHARED):
                shared = torch.load(path, mmap=True)
                shared["b"][0] = 7.0
                del shared
            out["b[0] in the file after writing 7 through MAP_SHARED"] = float(
                torch.load(path)["b"][0]
            )
            with zipfile.ZipFile(path) as archive:
                out["zipfile.testzip() finds a bad CRC in"] = archive.testzip()
        else:
            out["MAP_SHARED"] = "skipped: set_default_mmap_options is not supported on Windows"
        out["mmap options restored"] = SER.get_default_mmap_options() == _MAP_PRIVATE

        # map_location: where each storage goes. "cpu" is the usual way to open
        # a GPU checkpoint on a machine without one.
        out["map_location='cpu'"] = str(torch.load(path, map_location="cpu")["b"].device)
        # The meta device allocates nothing: shapes and dtypes without data.
        meta = torch.load(path, map_location=torch.device("meta"))
        out["map_location=meta: w shape, device"] = (tuple(meta["w"].shape), str(meta["w"].device))
        out["map_location={'cuda:0': 'cpu'}"] = str(
            torch.load(path, map_location={"cuda:0": "cpu"})["b"].device
        )
        seen: list[str] = []

        def where(storage: torch.UntypedStorage, location: str) -> torch.UntypedStorage:
            # Called once per storage with the location recorded at save time.
            seen.append(location)
            return SER.default_restore_location(storage, location)

        torch.load(path, map_location=where)
        out["map_location=callable saw locations"] = seen
    return out


@demo("Serialization helpers: skip_data, CRC32, endianness, config")
def serialization_helpers() -> dict[str, Any]:
    """The knobs around the file format. Each global setting is restored afterwards."""
    out: dict[str, Any] = {}
    data = {"w": torch.randn(1000, generator=torch.Generator().manual_seed(0))}

    # skip_data writes the archive with zeros where the tensor bytes go, to be
    # filled in by a separate pass (e.g. by a distributed writer).
    with SER.skip_data():
        skipped = _save_bytes(data)
    full = _save_bytes(data)
    out["file size, skip_data vs normal"] = (skipped.getbuffer().nbytes, full.getbuffer().nbytes)
    out["values loaded from the skip_data file"] = torch.load(skipped)["w"][:3]
    # Loading under skip_data builds tensors without reading their bytes.
    full.seek(0)
    with SER.skip_data():
        shell = torch.load(full)
    out["load under skip_data: shape, dtype"] = (tuple(shell["w"].shape), str(shell["w"].dtype))

    # CRC32 checksums cost time on large files; without them torch.load still
    # works but zip tools report the records as damaged.
    out["get_crc32_options()"] = SER.get_crc32_options()
    try:
        SER.set_crc32_options(False)
        no_crc = _save_bytes(data)
    finally:
        SER.set_crc32_options(True)
    with zipfile.ZipFile(no_crc) as archive:
        out["without CRC32: zip testzip() flags"] = archive.testzip()
    no_crc.seek(0)
    out["without CRC32: torch.load still works"] = bool(
        torch.equal(torch.load(no_crc)["w"], data["w"])
    )

    # Files record their byte order. The fallback for old files without that
    # record is None (meaning native) unless set.
    before = SER.get_default_load_endianness()
    out["get_default_load_endianness()"] = str(before)
    try:
        SER.set_default_load_endianness(SER.LoadEndianness.LITTLE)
        out["after set_default_load_endianness(LITTLE)"] = str(SER.get_default_load_endianness())
    finally:
        SER.set_default_load_endianness(before)
    out["restored"] = SER.get_default_load_endianness() == before

    # The same options as a config object (read here, not changed).
    config = torch.utils.serialization.config
    out["config.save.compute_crc32"] = config.save.compute_crc32
    out["config.save.storage_alignment"] = config.save.storage_alignment
    out["config.load.mmap"] = config.load.mmap
    out["check_module_version_greater_or_equal(torch, (2, 0))"] = (
        SER.check_module_version_greater_or_equal(torch, (2, 0))
    )
    return out


# ---------------------------------------------------------------------------
# DLPack and NumPy
# ---------------------------------------------------------------------------


@demo("DLPack: zero-copy exchange between libraries")
def dlpack_exchange() -> dict[str, Any]:
    """Hand a tensor to NumPy and back through the DLPack protocol.

    DLPack is a small C struct (pointer, shape, strides, dtype, device) that
    array libraries agree on. The consumer calls the producer's `__dlpack__`,
    and both end up viewing the same memory: no copy, and writes on either
    side are visible to the other.
    """
    array = np.arange(6, dtype=np.float32).reshape(2, 3)
    tensor = torch.from_dlpack(array)
    tensor[0, 0] = 100.0
    back = np.from_dlpack(tensor)
    back[1, 2] = -1.0
    out: dict[str, Any] = {
        "numpy array after tensor[0, 0] = 100": array.tolist(),
        "tensor after back[1, 2] = -1": tensor.tolist(),
        "torch.utils.dlpack.from_dlpack is the same function": dlpack.from_dlpack(array).data_ptr()
        == tensor.data_ptr(),
        "tensor.__dlpack_device__()": str(tensor.__dlpack_device__()),
        "type(tensor.__dlpack__())": type(tensor.__dlpack__()).__name__,
        "from_dlpack(array, copy=True) shares memory": torch.from_dlpack(
            array, copy=True
        ).data_ptr()
        == tensor.data_ptr(),
    }
    # Strides travel along: a transposed tensor stays a strided view.
    transposed = np.from_dlpack(torch.arange(12.0).reshape(3, 4).T)
    out["np view of a transposed tensor: strides (bytes)"] = transposed.strides

    # The legacy route through an explicit capsule; a capsule is single-use.
    capsule = dlpack.to_dlpack(tensor)
    out["to_dlpack capsule, first use shares"] = (
        torch.from_dlpack(capsule).data_ptr() == tensor.data_ptr()
    )
    try:
        torch.from_dlpack(capsule)
    except RuntimeError as err:
        out["the same capsule a second time"] = _error(err, 60)

    for name, value in {
        "export a tensor that requires grad": torch.ones(2, requires_grad=True),
        "export a tensor with the conjugate bit": torch.tensor([1 + 2j]).conj(),
        "bfloat16 to NumPy (NumPy has no bfloat16)": torch.ones(2, dtype=torch.bfloat16),
    }.items():
        try:
            np.from_dlpack(value)
            out[name] = "ok"
        except BufferError as err:
            out[name] = _error(err)

    # New in 2.15: an export-only wrapper that marks the data read-only for
    # the consumer. NumPy honours the flag; torch's own import ignores it.
    source = torch.arange(4.0)
    wrapped = dlpack.ReadOnlyTensorWrapper(source)
    view = np.from_dlpack(wrapped)
    out["ReadOnlyTensorWrapper -> NumPy writeable"] = bool(view.flags.writeable)
    try:
        wrapped + 1
    except RuntimeError as err:
        out["wrapped + 1"] = _error(err, 60)
    reimported = torch.from_dlpack(wrapped)
    reimported[0] = 9.0
    out["torch.from_dlpack(wrapper) then [0] = 9: source"] = source.tolist()

    # The reverse pitfall: a read-only NumPy array becomes a writable tensor.
    frozen = np.arange(3.0)
    frozen.flags.writeable = False
    torch.from_dlpack(frozen)[0] = 7.0
    out["read-only NumPy array after a write through torch"] = frozen.tolist()
    return out


@demo("NumPy interop: what is shared and what is copied")
def numpy_bridge() -> list[dict[str, Any]]:
    """Each way between NumPy and torch, and whether the two sides share memory.

    Sharing is the default wherever no conversion is needed (same dtype,
    CPU, compatible strides). A copy happens when you ask for one or when the
    layout or dtype must change.
    """
    rows: list[dict[str, Any]] = []

    def row(call: str, result: Any, shares: bool | None, note: str = "") -> None:
        dtype = getattr(result, "dtype", "")
        rows.append(
            {"call": call, "shares memory": shares, "result dtype": str(dtype), "note": note}
        )

    a = np.ones(3)  # float64, NumPy's default
    t = torch.from_numpy(a)
    row("torch.from_numpy(a)", t, t.data_ptr() == a.ctypes.data, "keeps float64")
    c = torch.tensor(a)
    row("torch.tensor(a)", c, c.data_ptr() == a.ctypes.data, "always copies")
    s = torch.as_tensor(a)
    row("torch.as_tensor(a)", s, s.data_ptr() == a.ctypes.data, "copies only if it must")
    f = torch.as_tensor(a, dtype=torch.float32)
    row(
        "torch.as_tensor(a, dtype=float32)",
        f,
        f.data_ptr() == a.ctypes.data,
        "a dtype change copies",
    )

    x = torch.arange(3.0)
    n = x.numpy()
    row("x.numpy()", n, n.ctypes.data == x.data_ptr())
    viewed = np.asarray(x)
    row("np.asarray(x)", viewed, viewed.ctypes.data == x.data_ptr(), "through x.__array__()")
    with warnings.catch_warnings():
        # NumPy 2 warns because Tensor.__array__ has no `copy` parameter yet.
        warnings.simplefilter("ignore", DeprecationWarning)
        copied = np.array(x)
    row("np.array(x)", copied, copied.ctypes.data == x.data_ptr(), "copies (DeprecationWarning)")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            np.array(x, copy=False)
    except ValueError as err:
        # NumPy cannot ask __array__ for a guaranteed view, so it refuses.
        row("np.array(x, copy=False)", None, None, _error(err, 50))
    arr = x.__array__()
    row("x.__array__()", arr, arr.ctypes.data == x.data_ptr())

    grad = torch.ones(2, requires_grad=True)
    try:
        grad.numpy()
    except RuntimeError as err:
        row("x.numpy() on a tensor that requires grad", None, None, _error(err, 50))
    forced = grad.numpy(force=True)
    row(
        "x.numpy(force=True)",
        forced,
        forced.ctypes.data == grad.data_ptr(),
        "detaches; copies only off the CPU",
    )

    reversed_ = np.arange(4.0)[::-1]
    try:
        torch.from_numpy(reversed_)
    except ValueError as err:
        row("torch.from_numpy(a[::-1])", None, None, _error(err, 50))
    fixed = torch.from_numpy(reversed_.copy())
    row("torch.from_numpy(a[::-1].copy())", fixed, False, "negative strides need a copy")

    mixed = np.float64(2.0) * torch.ones(2)
    row("np.float64(2.0) * torch.ones(2)", mixed, None, f"returns a {type(mixed).__name__}")
    return rows
