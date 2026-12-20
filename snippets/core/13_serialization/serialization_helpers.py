"""Serialization helpers: skip_data, CRC32, endianness, config

From torch-tour core/13, Serialization and interop. Runs on its own; needs torch.

Generated from src/torch_tour/core/t13_serialization.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import io
import zipfile
from typing import Any

import torch

SER = torch.serialization


def _save_bytes(obj: Any) -> io.BytesIO:
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    buffer.seek(0)
    return buffer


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(serialization_helpers())
