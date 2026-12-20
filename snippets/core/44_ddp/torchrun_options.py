"""torchrun's options, parsed without launching

From torch-tour core/44, DistributedDataParallel. Runs on its own; needs only the standard library.

Generated from src/torch_tour/core/t44_ddp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import os
from typing import Any


def torchrun_options(
    arguments: str = "--nnodes=1:4 --nproc-per-node=2 --max-restarts=3",
) -> dict[str, Any]:
    """How torchrun reads its command line: the launch configuration behind the flags."""
    from torch.distributed import run as torchrun

    saved = dict(os.environ)
    try:
        # With the variable already set, torchrun does not print its banner
        # about choosing a thread count for the workers.
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        args = torchrun.parse_args([*arguments.split(), "train.py", "--lr", "0.1"])
        # config_from_args sets OMP_NUM_THREADS=1 in this process when several
        # workers are requested; the finally block undoes that.
        config, entrypoint, script_args = torchrun.config_from_args(args)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    return {
        "min_nodes : max_nodes": f"{config.min_nodes} : {config.max_nodes}",
        "nproc_per_node": config.nproc_per_node,
        # If any worker fails, all are stopped and the group is started again,
        # at most this many times. Scripts must therefore resume from a checkpoint.
        "max_restarts": config.max_restarts,
        "rdzv_backend": config.rdzv_backend,
        "rdzv_endpoint": config.rdzv_endpoint or "(default)",
        "monitor_interval (s)": config.monitor_interval,
        "start_method": config.start_method,
        "entrypoint": str(entrypoint),
        "arguments passed to the script": script_args,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(torchrun_options())
