"""Run generated snippets in a process where torch_tour cannot be imported.

Used by tests/test_snippets.py: it proves that each file in snippets/ really
runs on its own. Reads a pickled list of jobs (one topic folder each run), and
prints one JSON line per snippet: {"file", "status": ok|skip|fail, "detail"}.

    python tools/run_snippets.py JOBS.pickle
"""

from __future__ import annotations

import importlib
import importlib.abc
import inspect
import json
import pickle
import sys
import traceback


class _BlockProject(importlib.abc.MetaPathFinder):
    """Any `import torch_tour...` fails: a snippet must not need the project."""

    def find_spec(self, name, path=None, target=None):
        if name == "torch_tour" or name.startswith("torch_tour."):
            raise ImportError(f"snippets must not import {name}")
        return None


def main() -> int:
    sys.meta_path.insert(0, _BlockProject())
    with open(sys.argv[1], "rb") as handle:
        folder, jobs = pickle.load(handle)
    # Import each snippet by its file name, as `python snippet.py` would find
    # its own folder first. Worker processes started with spawn import the
    # same name to find the functions they run.
    sys.path.insert(0, folder)
    for stem, function, kwargs in jobs:
        try:
            module = importlib.import_module(stem)
            result = getattr(module, function)(**kwargs)
            if inspect.isgenerator(result):
                result = list(result)
            status, detail = "ok", ""
        except Exception as err:
            # Snippets define their own copy of Unavailable when they need it.
            if type(err).__name__ == "Unavailable":
                status, detail = "skip", str(err)
            else:
                status, detail = "fail", traceback.format_exc(limit=-8)
        print(json.dumps({"file": stem, "status": status, "detail": detail}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
