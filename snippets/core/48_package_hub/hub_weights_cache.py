"""The download cache, fed from a file:// URL

From torch-tour core/48, Packaging and hub. Runs on its own; needs torch.

Generated from src/torch_tour/core/t48_package_hub.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.hub
import torch.utils.model_zoo


def _hashed_checkpoint(folder: Path, values: torch.Tensor) -> Path:
    """Save a state_dict under the name hub's check_hash expects: <name>-<sha256 prefix>.pth."""
    plain = folder / "weights.pth"
    torch.save({"weight": values}, plain)
    digest = hashlib.sha256(plain.read_bytes()).hexdigest()
    return plain.rename(folder / f"tiny-{digest[:10]}.pth")


def hub_weights_cache(n: int = 4) -> dict[str, Any]:
    """load_state_dict_from_url and download_url_to_file without the network.

    Both read any URL urllib can open. A file:// URL shows the caching and the
    hash check exactly as a real download would, but reads a local file.
    """
    previous_dir = torch.hub.get_dir()
    messages = io.StringIO()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            torch.hub.set_dir(Path(tmp) / "hub")
            checkpoint = _hashed_checkpoint(Path(tmp), torch.arange(float(n)))
            url = checkpoint.as_uri()
            # check_hash=True: the part after the last '-' in the file name
            # must be a prefix of the file's SHA-256. weights_only=True refuses
            # pickled code, which matters for files from the internet.
            # The "Downloading: ..." line goes to stdout even with progress=False.
            with contextlib.redirect_stdout(messages):
                state = torch.hub.load_state_dict_from_url(
                    url, check_hash=True, progress=False, weights_only=True
                )
            cache = Path(torch.hub.get_dir()) / "checkpoints"
            cached_files = sorted(p.name for p in cache.iterdir())
            # A second call finds the file in <hub_dir>/checkpoints and does
            # not fetch it again, even if the source has gone.
            checkpoint.unlink()
            again = torch.utils.model_zoo.load_url(url, progress=False, weights_only=True)
            # download_url_to_file only copies; hash_prefix verifies the bytes.
            target = Path(tmp) / "copy.pth"
            torch.hub.download_url_to_file(
                (cache / cached_files[0]).as_uri(), str(target), progress=False
            )
            try:
                torch.hub.download_url_to_file(
                    (cache / cached_files[0]).as_uri(),
                    str(Path(tmp) / "bad.pth"),
                    hash_prefix="0000000000",
                    progress=False,
                )
                mismatch = "no error"
            except RuntimeError as err:
                mismatch = f"RuntimeError: {str(err)[:80]}..."
            bad_left_behind = (Path(tmp) / "bad.pth").exists()
    finally:
        torch.hub.set_dir(previous_dir)
    return {
        "state_dict": {k: v.tolist() for k, v in state.items()},
        "message": messages.getvalue().strip(),
        "files in <hub_dir>/checkpoints": cached_files,
        "second call served from the cache": torch.equal(again["weight"], state["weight"]),
        # The page torch.utils.model_zoo says "Moved to torch.hub": same object.
        "model_zoo.load_url is hub.load_state_dict_from_url": (
            torch.utils.model_zoo.load_url is torch.hub.load_state_dict_from_url
        ),
        "download_url_to_file wrote": target.name,
        "wrong hash_prefix": mismatch,
        "file kept after a hash mismatch": bad_left_behind,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(hub_weights_cache())
