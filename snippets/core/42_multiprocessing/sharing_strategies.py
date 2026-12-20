"""Sharing strategies and start methods

From torch-tour core/42, Multiprocessing and futures. Runs on its own; needs torch.

Generated from src/torch_tour/core/t42_multiprocessing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import sys
from typing import Any

import torch.multiprocessing as mp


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(sharing_strategies())
