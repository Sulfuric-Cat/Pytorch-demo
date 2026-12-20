"""torch.save / torch.load and the file format

From torch-tour core/13, Serialization and interop. Runs on its own; needs torch.

Generated from src/torch_tour/core/t13_serialization.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import io
import struct
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import torch


def _save_bytes(obj: Any) -> io.BytesIO:
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    buffer.seek(0)
    return buffer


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(save_and_load())
