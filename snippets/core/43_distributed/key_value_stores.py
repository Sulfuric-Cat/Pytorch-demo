"""Key-value stores: TCPStore, FileStore, HashStore

From torch-tour core/43, Distributed basics on gloo. Runs on its own; needs torch.

Generated from src/torch_tour/core/t43_distributed.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch.distributed as dist

# TCPStore defaults to a libuv-based server, which torch's Windows build does
# not include ("use_libuv was requested but PyTorch was built without libuv
# support"). The store init_process_group makes works there; one built
# directly needs use_libuv=False.
_LIBUV = sys.platform != "win32"


def _attempt(call: Any) -> Any:
    """Run one experiment in a worker and turn an exception into text.

    An unsupported collective raises before anything is sent, on every rank
    alike, so the ranks stay in step and the next experiment can still run.
    """
    try:
        return call()
    except Exception as err:
        return f"{type(err).__name__}: {str(err).strip().splitlines()[0][:200]}"


def key_value_stores(file_store_waits: bool = False) -> list[dict[str, Any]]:
    """The same operations on the three stores, in this process.

    A store is how ranks find each other (`init_process_group` writes each
    rank's address into one), and it is also a small coordination service of
    its own: counters, compare-and-set, waiting for a key.
    """
    wait = timedelta(milliseconds=50)
    rows: dict[str, dict[str, Any]] = {}

    def record(store_name: str, op: str, call: Any) -> None:
        rows.setdefault(op, {"operation": op})[store_name] = str(_attempt(call))

    with tempfile.TemporaryDirectory() as tmp:
        stores: dict[str, dist.Store] = {}
        # In-process only: a dict behind a mutex, handy for tests. The Windows
        # build of torch does not include it.
        if hasattr(dist, "HashStore"):
            stores["HashStore"] = dist.HashStore()
        stores |= {
            # A file with fcntl locking: any process that sees the file can join.
            "FileStore": dist.FileStore(str(Path(tmp) / "store"), 1),
            # A server and clients over TCP. Port 0 asks for a free port, which
            # `.port` then reports; 127.0.0.1 avoids resolving "localhost".
            "TCPStore": dist.TCPStore(
                "127.0.0.1",
                0,
                None,
                True,
                timedelta(seconds=20),
                wait_for_workers=False,
                use_libuv=_LIBUV,
            ),
        }
        names = list(stores)
        for name, store in stores.items():
            record(
                name, 'set("k", "v1"); get("k")', lambda s=store: (s.set("k", "v1"), s.get("k"))[1]
            )
            # add is an atomic counter: this is how ranks count each other in.
            record(name, 'add("n", 5); add("n", 2)', lambda s=store: (s.add("n", 5), s.add("n", 2)))
            record(
                name,
                'check(["k"]), check(["k", "zz"])',
                lambda s=store: (s.check(["k"]), s.check(["k", "zz"])),
            )
            # compare_set writes only if the current value equals the expected
            # one, and returns the value that is stored afterwards.
            record(
                name,
                'compare_set("k", "other", "v2")',
                lambda s=store: s.compare_set("k", "other", "v2"),
            )
            record(
                name, 'compare_set("k", "v1", "v2")', lambda s=store: s.compare_set("k", "v1", "v2")
            )
            record(
                name,
                'append("log", "a"); append("log", "b")',
                lambda s=store: (s.append("log", "a"), s.append("log", "b"), s.get("log"))[2],
            )
            record(
                name,
                "multi_set / multi_get",
                lambda s=store: (s.multi_set(["p", "q"], ["1", "2"]), s.multi_get(["p", "q"]))[1],
            )
            record(name, "num_keys()", lambda s=store: s.num_keys())
            record(name, 'wait(["k"])', lambda s=store: s.wait(["k"], wait))
            # FileStore polls its file about once a second, so a 50 ms timeout
            # still takes a second there; it only joins in when asked to.
            if name != "FileStore" or file_store_waits:
                # Waiting for a key nobody sets is how a missing rank shows up.
                record(name, 'wait(["missing"], 50 ms)', lambda s=store: s.wait(["missing"], wait))
                # get() blocks until the key exists, up to the store's timeout.
                record(
                    name,
                    'get("missing") after set_timeout(50 ms)',
                    lambda s=store: (s.set_timeout(wait), s.get("missing"))[1],
                )
            record(
                name,
                'delete_key("k") twice',
                lambda s=store: (s.delete_key("k"), s.delete_key("k")),
            )
            record(name, "num_keys() after delete", lambda s=store: s.num_keys())
        tcp = stores["TCPStore"]
        try:
            tcp.wait(["nobody sets this"], wait)
            kind = "no error"
        except dist.DistStoreError as err:
            # Store failures have their own type, a subclass of RuntimeError, so a
            # rendezvous problem can be told apart from other runtime errors.
            kind = f"{type(err).__name__}, a RuntimeError: {isinstance(err, RuntimeError)}"
        rows["TCPStore timeout raises"] = {"operation": "a timeout raises", "TCPStore": kind}
        # A second TCPStore object is a client of the first one's server.
        client = dist.TCPStore(
            "127.0.0.1", tcp.port, None, False, timedelta(seconds=20), use_libuv=_LIBUV
        )
        record("TCPStore", "a client store reads n", lambda: client.get("n"))
        # PrefixStore namespaces keys, so several groups can share one store.
        dist.PrefixStore("job1", tcp).set("x", "1")
        record(
            "TCPStore",
            'PrefixStore("job1", store).set("x") is stored as',
            lambda: [key for key in tcp.list_keys() if "x" in key],
        )
    # Every row gets every column, so the table has no holes where a store was left out.
    return [
        {"operation": op, **{name: row.get(name, "") for name in names}} for op, row in rows.items()
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(key_value_stores())
