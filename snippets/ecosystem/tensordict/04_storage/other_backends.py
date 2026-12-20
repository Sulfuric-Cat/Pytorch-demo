"""Other backends: HDF5, zarr, Arrow/Parquet, safetensors

From torch-tour tensordict/04, Memory-mapped storage and import/export. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t04_storage.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path
from typing import Any

import tensordict
import torch


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(other_backends())
