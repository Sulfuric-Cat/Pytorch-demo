"""torchrun: launch a script and read the environment it sets

From torch-tour core/44, DistributedDataParallel. Runs on its own; needs only the standard library.

Generated from src/torch_tour/core/t44_ddp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


def free_port(host: str = "127.0.0.1") -> int:
    """A TCP port that is free right now on `host`.

    Binding to port 0 lets the operating system choose. The port is not
    reserved, so use it immediately; a fixed port would collide as soon as two
    demos or test runs overlap. The explicit IPv4 address avoids "localhost",
    which may resolve to IPv6 first and fail where IPv6 is disabled.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


_TIMEOUT = 120.0


# What torchrun executes in every worker. It is an ordinary training script:
# no ranks or addresses on the command line, everything arrives in the environment.
TORCHRUN_SCRIPT = """\
import json, os, sys
from pathlib import Path

import torch
import torch.distributed as dist

names = ["RANK", "LOCAL_RANK", "GROUP_RANK", "ROLE_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE",
         "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "OMP_NUM_THREADS"]
env = {name: os.environ.get(name) for name in names}
env.update({k: v for k, v in os.environ.items() if k.startswith("TORCHELASTIC_")})
attempt = int(os.environ["TORCHELASTIC_RESTART_COUNT"])
if sys.argv[2] == "fail-once" and attempt == 0 and env["RANK"] == "1":
    raise SystemExit(3)                      # simulate a crash in the first attempt

dist.init_process_group("gloo")              # env:// reads RANK, WORLD_SIZE, MASTER_*
x = torch.ones(1) * (dist.get_rank() + 1)
dist.all_reduce(x)
env["all_reduce(rank + 1)"] = x.item()
env["is_torchelastic_launched()"] = dist.is_torchelastic_launched()
out = Path(sys.argv[1]) / f"rank{dist.get_rank()}_attempt{attempt}.json"
out.write_text(json.dumps(env))
dist.destroy_process_group()
"""


def torchrun_launch(nproc: int = 2, fail_first_attempt: bool = False) -> dict[str, Any]:
    """Run a tiny script with `python -m torch.distributed.run` (what the
    `torchrun` command is) and collect the environment each worker saw.

    With `fail_first_attempt` rank 1 exits with an error once; `--max-restarts 1`
    lets the agent stop all workers and start the whole group again.
    """
    if sys.platform == "win32":
        # Both built-in rendezvous backends (c10d and static) create their
        # TCPStore with the default use_libuv=True and do not read USE_LIBUV,
        # while torch's Windows build has no libuv. So torchrun cannot start
        # workers on native Windows with this release.
        raise Unavailable(
            "torchrun cannot rendezvous on native Windows in torch 2.15: its stores ask "
            "for libuv, which the Windows build does not include.",
            "Use WSL, or start workers with torch.multiprocessing as the other demos do.",
        )
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "train.py"
        script.write_text(TORCHRUN_SCRIPT, encoding="utf-8")
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc-per-node={nproc}",
            # The c10d rendezvous on a port that is free right now. The default
            # (static rendezvous, port 29500) collides as soon as two jobs run
            # on one machine.
            "--rdzv-backend=c10d",
            f"--rdzv-endpoint=127.0.0.1:{free_port()}",
            "--max-restarts=1",
            # Keep the agent's log and error files inside the temporary folder.
            f"--log-dir={Path(tmp) / 'logs'}",
            str(script),
            tmp,
            "fail-once" if fail_first_attempt else "run",
        ]
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        try:
            output, _ = process.communicate(timeout=_TIMEOUT)
        except subprocess.TimeoutExpired:
            # SIGTERM first: the agent forwards it to its workers. Killing the
            # agent outright would leave them running.
            process.terminate()
            try:
                process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
            raise RuntimeError(f"torchrun did not finish within {_TIMEOUT:.0f} s") from None
        files = sorted(Path(tmp).glob("rank*_attempt*.json"))
        workers = [json.loads(file.read_text()) for file in files]
    if process.returncode != 0:
        # The agent's traceback can be long; keep every line naming an error
        # (the inner cause comes first) plus the end of the output.
        errors = [line for line in output.splitlines() if "Error" in line]
        raise RuntimeError(
            f"torchrun exited with code {process.returncode}:\n"
            + "\n".join(errors[:20])
            + f"\n...\n{output[-1500:]}"
        )
    shown = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
    extra = ("TORCHELASTIC_RESTART_COUNT", "TORCHELASTIC_MAX_RESTARTS", "TORCHELASTIC_RUN_ID")
    return {
        "command": " ".join(["python", *command[1:-3], "train.py", "..."]),
        "workers": [
            {
                **{name: worker[name] for name in (*shown, *extra)},
                "all_reduce(rank + 1)": worker["all_reduce(rank + 1)"],
                "is_torchelastic_launched()": worker["is_torchelastic_launched()"],
            }
            for worker in workers
        ],
        "all TORCHELASTIC_* variables": sorted(
            k for k in workers[0] if k.startswith("TORCHELASTIC_")
        ),
        "OMP_NUM_THREADS set by torchrun": workers[0]["OMP_NUM_THREADS"],
        "attempts that completed": sorted({w["TORCHELASTIC_RESTART_COUNT"] for w in workers}),
        "agent reported a failed worker": "failed (exitcode: 3)" in output,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(torchrun_launch())
