"""torch.hub with a local repository

From torch-tour core/48, Packaging and hub. Runs on its own; needs torch.

Generated from src/torch_tour/core/t48_package_hub.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

import torch
import torch.hub
import torch.utils.model_zoo

_HUBCONF = textwrap.dedent(
    '''\
    # Packages the entrypoints need; hub checks they are importable first.
    dependencies = ["torch"]

    from tinyhub_models import mlp as _mlp


    def tiny_mlp(hidden: int = 8):
        """A two-layer perceptron: 4 features in, 2 class scores out.

        hidden (int): width of the hidden layer
        """
        return _mlp(hidden)


    def _helper():
        # Leading underscore: a helper, not listed by torch.hub.list().
        pass
    '''
)


_HUB_MODELS = (
    "from torch import nn\n\n\n"
    "def mlp(hidden):\n"
    "    return nn.Sequential(nn.Linear(4, hidden), nn.ReLU(), nn.Linear(hidden, 2))\n"
)


def hub_local_repo(hidden: int = 8) -> dict[str, Any]:
    """Load, list and describe hubconf.py entrypoints without any network access.

    hub.load(source="local") reads a folder directly. hub.list and hub.help only
    accept "owner/repo[:ref]", but they read a repository that is already in the
    hub cache, so the demo writes one there, under a temporary hub dir.
    """
    previous_dir = torch.hub.get_dir()
    stderr = io.StringIO()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            # Everything hub writes (repositories, weights, trusted_list) goes
            # under get_dir(). A temp dir keeps ~/.cache untouched.
            torch.hub.set_dir(tmp)
            # The cache folder name is <owner>_<repo>_<ref>, as after a download.
            repo = Path(tmp) / "demo_tinyhub_main"
            (repo / "tinyhub_models").mkdir(parents=True)
            (repo / "hubconf.py").write_text(_HUBCONF)
            (repo / "tinyhub_models" / "__init__.py").write_text(_HUB_MODELS)
            with contextlib.redirect_stderr(stderr):
                local = torch.hub.load(str(repo), "tiny_mlp", source="local", hidden=hidden)
                # trust_repo: True adds the repo to <hub_dir>/trusted_list
                # without asking. "check" (the default) asks with input() for
                # repos that are neither trusted nor already cached, which
                # would block a notebook; False always asks.
                entrypoints = torch.hub.list("demo/tinyhub:main", trust_repo=True, verbose=False)
                doc = torch.hub.help("demo/tinyhub:main", "tiny_mlp", trust_repo=True)
                cached = torch.hub.load(
                    "demo/tinyhub:main", "tiny_mlp", hidden=hidden, trust_repo=True, verbose=False
                )
            trusted = (Path(tmp) / "trusted_list").read_text().split()
            hub_dir_used = torch.hub.get_dir() == tmp
            # hubconf's own imports land in sys.modules like any import (the
            # "known limitations" of the docs): two repos with a same-named
            # subpackage would collide.
            leaked = sorted(m for m in sys.modules if m.split(".")[0] == "tinyhub_models")
    finally:
        # There is no public "unset": set_dir(previous) restores the same path.
        torch.hub.set_dir(previous_dir)
        for name in [m for m in sys.modules if m.split(".")[0] == "tinyhub_models"]:
            del sys.modules[name]
    return {
        "hub.load(source='local')": str(local),
        "parameters": sum(p.numel() for p in local.parameters()),
        "hub.list('demo/tinyhub:main')": entrypoints,
        "hub.help('demo/tinyhub:main', 'tiny_mlp')": doc.strip(),
        "same architecture from the cache": str(cached) == str(local),
        "get_dir() pointed at the temp dir": hub_dir_used,
        # An already-cached repo counts as trusted, so nothing was added.
        "trusted_list": trusted,
        "hub messages (stderr)": stderr.getvalue().strip(),
        "left in sys.modules by hubconf": leaked,
        "get_dir() restored": torch.hub.get_dir() == previous_dir,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(hub_local_repo())
