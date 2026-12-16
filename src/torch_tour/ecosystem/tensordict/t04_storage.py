"""tensordict/04 · Memory-mapped storage and import/export.

Datasets and replay buffers often outgrow RAM, and processes that share data
should not each hold a copy. tensordict writes every leaf to its own
memory-mapped file: loading is instant because nothing is read until a page
is touched, and every process that maps the files sees the same bytes. The
same machinery saves and loads tensordicts (as a directory or a single
archive), and consolidation packs all leaves into one block so that pickling
and device transfers move one buffer. Tables come in and out through pandas,
CSV and JSON.

Docs: https://docs.pytorch.org/tensordict/stable/saving.html
      https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.MemoryMappedTensor.html
      https://docs.pytorch.org/tensordict/stable/reference/tensordict.html
"""

from __future__ import annotations

import contextlib
import importlib.util
import logging
import pickle
import tempfile
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch

from torch_tour.env import Unavailable, optional_import
from torch_tour.registry import Api, Topic, demo

tensordict = optional_import("tensordict")
td_utils = optional_import("tensordict.utils")

_TD = "tensordict.TensorDict"
_MMT = "tensordict.MemoryMappedTensor"

TOPIC = Topic(
    id="tensordict/04",
    title="Memory-mapped storage and import/export",
    summary=(
        "MemoryMappedTensor, saving a tensordict as a directory of memory-mapped files or as "
        "one .tdz archive, loading lazily (also onto the meta device or one subtree), "
        "read-only versus read-write mappings, appending rows on disk, consolidation into "
        "one buffer for fast pickling, and tables through pandas, CSV and JSON. The HDF5, "
        "zarr, Arrow/Parquet and safetensors backends run when their package is installed."
    ),
    requires=("lib:tensordict",),
    apis=(
        Api(_MMT),
        Api(f"{_MMT}.from_tensor"),
        Api(f"{_MMT}.from_filename"),
        Api(f"{_MMT}.empty"),
        Api(f"{_MMT}.zeros"),
        Api(f"{_MMT}.ones"),
        Api(f"{_MMT}.full"),
        Api(f"{_MMT}.zeros_like"),
        Api(f"{_MMT}.filename"),
        Api(f"{_TD}.memmap"),
        Api(f"{_TD}.memmap_"),
        Api(f"{_TD}.memmap_like"),
        Api(f"{_TD}.is_memmap"),
        Api(f"{_TD}.saved_path"),
        Api(f"{_TD}.load_memmap"),
        Api(f"{_TD}.save"),
        Api("tensordict.memmap"),
        Api("tensordict.save"),
        Api("tensordict.load"),
        Api("tensordict.load_memmap"),
        Api("tensordict.append_memmap"),
        Api("tensordict.pack_memmap"),
        Api("tensordict.unpack_memmap"),
        Api("tensordict.is_memmap_archive"),
        Api("tensordict.refresh_archive_checksums"),
        Api("tensordict.utils.print_directory_tree"),
        Api(f"{_TD}.consolidate"),
        Api(f"{_TD}.is_consolidated"),
        Api("tensordict.from_consolidated"),
        Api(f"{_TD}.to_pandas"),
        Api("tensordict.from_pandas"),
        Api(f"{_TD}.to_csv"),
        Api("tensordict.from_csv"),
        Api(f"{_TD}.to_json"),
        Api("tensordict.from_json"),
        Api(f"{_TD}.to_h5"),
        Api("tensordict.from_h5"),
        Api("tensordict.PersistentTensorDict"),
        Api(f"{_TD}.to_zarr"),
        Api("tensordict.from_zarr"),
        Api("tensordict.to_arrow"),
        Api("tensordict.from_arrow"),
        Api(f"{_TD}.to_parquet"),
        Api("tensordict.from_parquet"),
        Api("tensordict.to_safetensors"),
        Api("tensordict.from_safetensors"),
    ),
    docs=(
        "https://docs.pytorch.org/tensordict/stable/saving.html",
        "https://docs.pytorch.org/tensordict/stable/tutorials/data_fashion.html",
    ),
)


def _dataset(rows: int = 100, features: int = 8, seed: int = 0) -> Any:
    g = torch.Generator().manual_seed(seed)
    td = tensordict.TensorDict(
        obs=torch.randn(rows, features, generator=g),
        action=torch.randint(0, 4, (rows,), generator=g),
        episode={"step": torch.arange(rows), "done": torch.zeros(rows, dtype=torch.bool)},
        batch_size=[rows],
    )
    td["env_name"] = "CartPole"
    return td


def _files(root: Path) -> dict[str, int]:
    """Every file under `root` with its size, keyed by its path relative to `root`."""
    return {
        p.relative_to(root).as_posix(): p.stat().st_size
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


@contextlib.contextmanager
def _captured_tensordict_log() -> Iterator[list[str]]:
    """Collect what tensordict logs (at INFO) instead of letting it print to stderr.

    The "tensordict" logger has its own stderr handler. It is swapped for a
    collecting one and restored on exit, so no global logging state leaks.
    """
    lines: list[str] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(record.getMessage())

    logger = logging.getLogger("tensordict")
    saved_handlers, saved_level = logger.handlers[:], logger.level
    logger.handlers = [_Collect()]
    logger.setLevel(logging.INFO)
    try:
        yield lines
    finally:
        logger.handlers = saved_handlers
        logger.setLevel(saved_level)


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------


@demo("MemoryMappedTensor: a tensor whose bytes live in a file")
def memory_mapped_tensor(n: int = 6, value: float = 42.0) -> dict[str, Any]:
    """A MemoryMappedTensor is an ordinary tensor backed by a file mapping.

    Two mappings of the same file see each other's writes: that is how
    processes share data without copying. Without a filename the data lives
    in anonymous memory instead, and asking for the filename raises.
    """
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "values.memmap"
        first = tensordict.MemoryMappedTensor.from_tensor(torch.arange(float(n)), filename=path)
        # A second, independent mapping of the same file, as another process
        # would open it: it needs the dtype and shape, which the raw file lacks.
        second = tensordict.MemoryMappedTensor.from_filename(
            path, dtype=torch.float32, shape=torch.Size([n])
        )
        first[0] = value
        out["type"] = type(first).__name__
        out["file name"] = Path(first.filename).name
        out["file size (bytes)"] = path.stat().st_size
        out["second mapping sees the write"] = float(second[0])
        # Views stay memory-mapped; results of computations are plain tensors.
        out["type(first[1:3]), type(first + 1)"] = (
            type(first[1:3]).__name__,
            type(first + 1).__name__,
        )
        out["empty((2, 3), int64) with a file"] = list(
            tensordict.MemoryMappedTensor.empty(
                (2, 3), dtype=torch.int64, filename=Path(tmp) / "e.memmap"
            ).shape
        )
        del first, second
    anonymous = tensordict.MemoryMappedTensor.zeros(3)
    try:
        _ = anonymous.filename
    except RuntimeError as err:
        out["zeros(3).filename"] = f"RuntimeError: {err}"
    out["ones(2), full(2, fill_value=7)"] = (
        tensordict.MemoryMappedTensor.ones(2).tolist(),
        tensordict.MemoryMappedTensor.full(2, fill_value=7.0).tolist(),
    )
    out["zeros_like(arange(4)).shape"] = list(
        tensordict.MemoryMappedTensor.zeros_like(torch.arange(4.0)).shape
    )
    return out


@demo("memmap a tensordict, then load it lazily")
def memmap_directory(rows: int = 100, features: int = 8) -> dict[str, Any]:
    """td.memmap(prefix) writes one file per leaf plus a meta.json per level.

    The directory mirrors the nesting of keys, so a nested tensordict is a
    subdirectory and can be loaded on its own (subpath). Loading onto the
    "meta" device reads no data at all: useful to inspect a large dataset's
    structure. Non-tensor entries are stored in their own meta.json.
    """
    td = _dataset(rows, features)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "dataset"
        mapped = td.memmap(root)
        with _captured_tensordict_log() as logged:
            tree = td_utils.print_directory_tree(str(root), display_metadata=True)
        loaded = tensordict.TensorDict.load_memmap(root)
        out: dict[str, Any] = {
            "files": _files(root),
            "print_directory_tree": tree,
            "tree lines also logged": len(logged),
            "memmap(): type of a leaf": type(mapped["obs"]).__name__,
            # memmap() returns a locked, memory-mapped tensordict.
            "is_memmap(), is_locked": (mapped.is_memmap(), mapped.is_locked),
            "saved_path": Path(mapped.saved_path).name,
            "load_memmap(): leaf type": type(loaded["obs"]).__name__,
            # A loaded tensordict is not locked, so new keys would live in RAM:
            # it does not count as memory-mapped.
            "load_memmap().is_memmap()": loaded.is_memmap(),
            "round trip equal": bool((loaded.exclude("env_name") == td.exclude("env_name")).all()),
            "non-tensor entry": loaded["env_name"],
            'load(subpath="episode")': repr(tensordict.load(root, subpath="episode")),
            'load_memmap(device="meta")': repr(
                tensordict.load_memmap(root, device="meta").select("obs")
            ),
        }
        # memmap_like writes files of the right size and dtype, but no data.
        like = td.memmap_like(Path(tmp) / "empty")
        out["memmap_like: obs is all zeros"] = bool((like["obs"] == 0).all())
        # memmap_ converts in place: the same tensordict, now file-backed.
        inplace = td.clone()
        inplace.memmap_(Path(tmp) / "inplace")
        out["memmap_ in place: leaf type"] = type(inplace["obs"]).__name__
        # tensordict.memmap and tensordict.save are the same function forms.
        out["tensordict.memmap(td, p), tensordict.save(td, p) return"] = (
            type(tensordict.memmap(td, Path(tmp) / "fn")).__name__,
            type(tensordict.save(td, Path(tmp) / "fn2")).__name__,
        )
        del mapped, loaded, like, inplace
    return out


@demo("Read-only and read-write mappings")
def mapping_modes(mode: str = "r") -> dict[str, Any]:
    """`mode="r"` maps copy-on-write: writes stay in this process. `"r+"` writes the file.

    The default for a writable directory is "r+", so an in-place op on a
    loaded leaf changes the dataset on disk. Load with "r" when the data must
    not change, for example a dataset shared by several experiments.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data"
        tensordict.TensorDict(x=torch.zeros(5), batch_size=[5]).memmap(root)
        loaded = tensordict.TensorDict.load_memmap(root, mode=mode)
        loaded["x"].add_(1)
        seen_here = loaded["x"].tolist()
        # Drop the mapping before reading the file again (and before the
        # temporary folder is deleted, which Windows refuses for open files).
        del loaded
        on_disk = tensordict.load_memmap(root)["x"].tolist()
    return {"mode": mode, "after add_(1) in this process": seen_here, "file content": on_disk}


@demo("Growing a dataset on disk with append_memmap")
def appending(chunks: int = 3, rows: int = 10) -> dict[str, Any]:
    """append_memmap adds rows to every leaf file without loading the existing data.

    Data collection can write each new chunk as it arrives; readers that load
    the directory afterwards see the new number of rows.
    """
    sizes = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "buffer"
        tensordict.save(_dataset(rows), root)
        sizes.append(len(tensordict.load(root)))
        for i in range(1, chunks):
            # One writer at a time: append_memmap is not safe for concurrent writers.
            tensordict.append_memmap(root, _dataset(rows, seed=i))
            sizes.append(len(tensordict.load(root)))
        obs_bytes = (root / "obs.memmap").stat().st_size
    return {"rows after each chunk": sizes, "obs.memmap bytes at the end": obs_bytes}


@demo("One-file archives (.tdz)")
def archives(rows: int = 100) -> dict[str, Any]:
    """A prefix ending in ".tdz" writes one zip file instead of a directory.

    The payloads are stored uncompressed and aligned, so loading still
    memory-maps them. A single file is easier to copy and upload; the
    directory form is easier to append to. In-place writes through an "r+"
    mapping leave the zip's CRC checksums stale until
    refresh_archive_checksums recomputes them.
    """
    td = _dataset(rows)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        td.save(tmp_path / "data.tdz")
        td.save(tmp_path / "data")
        out: dict[str, Any] = {
            "is_memmap_archive(.tdz), (dir)": (
                tensordict.is_memmap_archive(tmp_path / "data.tdz"),
                tensordict.is_memmap_archive(tmp_path / "data"),
            ),
            "archive bytes": (tmp_path / "data.tdz").stat().st_size,
            "directory bytes": sum(_files(tmp_path / "data").values()),
            "zip entries": sorted(zipfile.ZipFile(tmp_path / "data.tdz").namelist()),
        }
        loaded = tensordict.TensorDict.load_memmap(tmp_path / "data.tdz")
        out["loaded from archive: batch_size"] = list(loaded.batch_size)
        unpacked = tensordict.unpack_memmap(tmp_path / "data.tdz", tmp_path / "unpacked")
        out["unpack_memmap gives the directory"] = sorted(_files(unpacked)) == sorted(
            _files(tmp_path / "data")
        )
        repacked = tensordict.pack_memmap(tmp_path / "data", tmp_path / "repacked.tdz")
        out["pack_memmap(dir) -> archive"] = tensordict.is_memmap_archive(repacked)
        # An archive maps read-only by default; "r+" writes into the zip in place.
        writable = tensordict.TensorDict.load_memmap(tmp_path / "data.tdz", mode="r+")
        writable["obs"].add_(1)
        del writable, loaded
        with zipfile.ZipFile(tmp_path / "data.tdz") as zf:
            out["zip testzip() after an r+ write"] = zf.testzip()
        tensordict.refresh_archive_checksums(tmp_path / "data.tdz")
        with zipfile.ZipFile(tmp_path / "data.tdz") as zf:
            out["after refresh_archive_checksums"] = zf.testzip()
    return out


@demo("consolidate: all leaves in one buffer")
def consolidation(leaves: int = 200, rows: int = 64) -> dict[str, Any]:
    """Pickling, sending or moving a tensordict of many small leaves costs one operation per leaf.

    consolidate() copies the leaves into one storage and returns views of
    it. Pickle (used by multiprocessing queues and DataLoader workers) then
    serialises one buffer. consolidate(filename=...) puts that buffer in a
    file that from_consolidated reads back.
    """
    g = torch.Generator().manual_seed(0)
    td = tensordict.TensorDict(
        {f"leaf{i}": torch.randn(rows, generator=g) for i in range(leaves)}, batch_size=[rows]
    )
    packed = td.consolidate()
    timings, sizes = {}, {}
    for name, obj in (("plain", td), ("consolidated", packed)):
        start = time.perf_counter()
        for _ in range(5):
            blob = pickle.dumps(obj)
        timings[name] = (time.perf_counter() - start) / 5 * 1e3
        sizes[name] = len(blob)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "td.bin"
        td.consolidate(filename=path)
        restored = tensordict.from_consolidated(path)
        same = bool((restored == td).all())
        del restored
    return {
        "is_consolidated() before / after": (td.is_consolidated(), packed.is_consolidated()),
        # A consolidated tensordict is locked: its views must stay in the buffer.
        "consolidated is locked": packed.is_locked,
        "leaves share one storage": len({v.untyped_storage().data_ptr() for v in packed.values()})
        == 1,
        "pickle milliseconds": {k: round(v, 3) for k, v in timings.items()},
        "pickle bytes": sizes,
        "from_consolidated(file) equals the original": same,
    }


@demo("Tables: pandas, CSV and JSON", requires=("lib:pandas",))
def tables(rows: int = 4) -> dict[str, Any]:
    """One column per entry, one row per batch element; strings become non-tensor entries.

    Text formats do not keep dtypes: float32 comes back from CSV as float64
    and from JSON as int64 when every value is whole. Cast after loading, or
    keep data in memmap files when the dtypes matter.
    """
    td = tensordict.TensorDict(
        x=torch.arange(float(rows)), label=torch.arange(rows) % 2, batch_size=[rows]
    )
    # A list becomes a NonTensorStack: one string per row, a text column in pandas.
    td["name"] = [f"item{i}" for i in range(rows)]
    df = td.to_pandas()
    from_df = tensordict.from_pandas(df, auto_batch_size=True)
    out: dict[str, Any] = {
        "to_pandas() columns and dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "from_pandas: x dtype": str(from_df["x"].dtype),
    }
    with tempfile.TemporaryDirectory() as tmp:
        csv, js = Path(tmp) / "t.csv", Path(tmp) / "t.json"
        td.to_csv(csv)
        td.to_json(js)
        out["CSV text"] = csv.read_text().strip().splitlines()[:3]
        out["JSON text"] = js.read_text()[:80] + "..."
        from_csv = tensordict.from_csv(csv, auto_batch_size=True)
        from_json = tensordict.from_json(js, auto_batch_size=True)
    out["x dtype: original / CSV / JSON"] = (
        str(td["x"].dtype),
        str(from_csv["x"].dtype),
        str(from_json["x"].dtype),
    )
    out["name column comes back as"] = type(from_csv["name"]).__name__
    nested = tensordict.TensorDict(a={"b": torch.zeros(2)}, batch_size=[2])
    try:
        nested.to_pandas()
    except ValueError as err:
        out["to_pandas() of a nested tensordict"] = f"ValueError: {err}"
    out["to_pandas(separator='.') columns"] = list(nested.to_pandas(separator=".").columns)
    return out


# Each optional format and the package it needs.
_BACKENDS = {
    "HDF5": "h5py",
    "zarr": "zarr",
    "Arrow and Parquet": "pyarrow",
    "safetensors": "safetensors",
}


def _round_trip(fmt: str, td: Any, folder: Path) -> Any:
    """Write `td` in one optional format and read it back."""
    if fmt == "HDF5":
        stored = td.to_h5(folder / "td.h5")
        # A PersistentTensorDict reads from the open file; close it before
        # the folder is deleted (Windows refuses to delete open files).
        back = tensordict.from_h5(folder / "td.h5").to_tensordict()
        stored.close()
        return back, isinstance(stored, tensordict.PersistentTensorDict)
    if fmt == "zarr":
        td.to_zarr(folder / "td.zarr")
        return tensordict.from_zarr(folder / "td.zarr").to_tensordict(), None
    if fmt == "Arrow and Parquet":
        table = tensordict.to_arrow(td)
        td.to_parquet(folder / "td.parquet")
        parquet = tensordict.from_parquet(folder / "td.parquet", auto_batch_size=True)
        return tensordict.from_arrow(table), list(parquet.keys())
    tensordict.to_safetensors(td, folder / "td.safetensors")
    return tensordict.from_safetensors(folder / "td.safetensors"), None


@demo("Other backends: HDF5, zarr, Arrow/Parquet, safetensors")
def other_backends() -> dict[str, Any]:
    """Each format needs its own package, which this project does not install by default.

    HDF5 and zarr are chunked array stores read by many tools, Arrow and
    Parquet are the columnar formats of the data-frame world, and
    safetensors is the weight format of model hubs. The formats whose
    package is installed are written and read back here.
    """
    present = {f: p for f, p in _BACKENDS.items() if importlib.util.find_spec(p) is not None}
    missing = sorted(set(_BACKENDS.values()) - set(present.values()))
    if not present:
        raise Unavailable(
            "None of the optional storage packages is installed: " + ", ".join(missing) + ".",
            "Run the notebook with one added, for example "
            "`uv run --with h5py marimo edit <notebook>`, to see that format written and read "
            "back.",
        )
    td = tensordict.TensorDict(x=torch.arange(6.0), label=torch.arange(6) % 3, batch_size=[6])
    out: dict[str, Any] = {"not installed": missing}
    with tempfile.TemporaryDirectory() as tmp:
        for fmt in present:
            try:
                back, extra = _round_trip(fmt, td, Path(tmp))
                out[fmt] = {
                    "round trip equal": bool(torch.equal(back["x"].float(), td["x"])),
                    "extra": extra,
                }
            except Exception as err:  # a version mismatch must not hide the other formats
                out[fmt] = f"{type(err).__name__}: {str(err)[:200]}"
    return out
