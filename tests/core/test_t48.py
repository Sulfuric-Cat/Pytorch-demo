"""Check core/48: packages are hermetic and isolated, the rules act as described, and
the hub demos never touch the network or leave the hub dir, sys.path or sys.modules
changed."""

from __future__ import annotations

import sys

import pytest
import torch.hub

from torch_tour.core import t48_package_hub as topic
from torch_tour.env import Unavailable


def _clean() -> bool:
    return not any(
        m.split(".")[0] in ("tinymodels", "tinyhub_models") for m in sys.modules
    ) and not any("tinymodels" in str(p) for p in sys.path)


def test_export_rules_decide_what_is_inside():
    out = topic.export_package(debug_action="mock")
    assert out["interned"] == ["tinymodels.helpers", "tinymodels.net"]
    assert out["mocked"] == ["tinymodels.debugtools"]
    # torch and the standard library were externed without a rule of their own.
    assert {"torch", "math", "collections"} <= set(out["externed"])
    assert '"tinymodels.net" -> "tinymodels.helpers"' in out["dependency_graph_string()"]
    assert out["get_rdeps('tinymodels.helpers')"] == ["tinymodels.net"]
    # A mocked module is still a file in the zip: a stub.
    assert out["has_file('tinymodels/debugtools.py')"] is True
    assert "_mock.py" in out["file_structure()"]
    assert "mock: tinymodels.debugtools" in out["hooks, in call order"]
    assert "tinymodels.helpers" in out["trace_dependencies(model)"]
    assert _clean()


def test_intern_ships_debugtools_and_deny_fails():
    interned = topic.export_package(debug_action="intern")
    assert "tinymodels.debugtools" in interned["interned"] and interned["mocked"] == []
    # Interning debugtools pulls in its own import of pdb.
    assert "pdb" in interned["externed"]
    denied = topic.export_package(debug_action="deny")
    assert "denied by a pattern" in denied["PackagingError"]
    assert denied["find_first_use_of_broken_modules"]["tinymodels.debugtools"][-1] == (
        "tinymodels.debugtools"
    )
    assert _clean()


def test_importer_isolation():
    out = topic.import_package(hidden=5, seed=1)
    assert out["same outputs as the original"] is True
    assert out["type(loaded) is net.TinyNet"] is False
    assert out["isinstance(loaded, net.TinyNet)"] is False
    assert out["type(loaded) is packaged module's TinyNet"] is True
    assert out["classes of two importers are the same object"] is False
    assert out["is_from_package(loaded)"] is True and out["is_from_package(original)"] is False
    assert out["type(loaded).__module__"].startswith("<torch_package_")
    assert out["importer.id()"] != out["second importer's id()"]
    assert (out["len(net.CREATED)"], out["len(packaged CREATED)"]) == (1, 0)
    assert out["calling a mocked function"].startswith("NotImplementedError")
    assert out["load_binary"] == [0, 1]
    assert out["python_version() of the writer"] == sys.version.split()[0]
    assert _clean()


def test_packaging_errors():
    rows = {row["rules"]: row for row in topic.packaging_errors(debug=True)}
    no_rule = rows["intern('tinymodels.net') only"]
    assert "did not match against any action pattern" in no_rule["error"]
    assert set(no_rule["first use"]) == {"tinymodels.helpers", "tinymodels.debugtools"}
    # debug=True puts the path into the message itself.
    assert "A path to tinymodels.helpers" in no_rule["error"]
    assert rows["extern('numpy', allow_empty=False)"]["error"].startswith("EmptyMatchError")


def test_package_tools():
    out = topic.package_tools(pattern="torch.*")
    assert out["GlobGroup('torch.*').matches"] == {
        "torch": False,
        "torch.nn": True,
        "torch.nn.functional": False,
        "torchvision.models": False,
        "numpy": False,
    }
    assert topic.package_tools(pattern="torch*.**")["GlobGroup('torch*.**').matches"][
        "torchvision.models"
    ]
    assert out["patched shapes.area(2, 3)"] == 12  # the second save_source_string won
    assert out["lab.note() via torch_package_importer"] == "read from inside the zip"
    assert out["lab.note_via_resources()"] == "read from inside the zip"
    assert out["colorsys copied into the zip"] is True
    assert out["get_unique_id() twice"] == ["0", "1"]
    # The documented all_paths is broken for multi-character names in this release.
    assert str(out["all_paths('lab', 'assets')"]).startswith("ValueError")


def test_hub_local_repo_leaves_no_trace():
    before = torch.hub.get_dir()
    out = topic.hub_local_repo(hidden=3)
    assert out["hub.list('demo/tinyhub:main')"] == ["tiny_mlp"]  # _helper is hidden
    assert out["hub.help('demo/tinyhub:main', 'tiny_mlp')"].startswith("A two-layer perceptron")
    assert out["parameters"] == 4 * 3 + 3 + 3 * 2 + 2
    assert out["same architecture from the cache"] is True
    assert out["left in sys.modules by hubconf"] == ["tinyhub_models"]
    assert out["get_dir() pointed at the temp dir"] is True
    assert torch.hub.get_dir() == before
    assert _clean()


def test_weights_cache_without_network():
    before = torch.hub.get_dir()
    out = topic.hub_weights_cache(n=3)
    assert out["state_dict"] == {"weight": [0.0, 1.0, 2.0]}
    assert out["second call served from the cache"] is True
    assert out["model_zoo.load_url is hub.load_state_dict_from_url"] is True
    assert out["wrong hash_prefix"].startswith("RuntimeError: invalid hash value")
    assert out["file kept after a hash mismatch"] is False
    assert out["message"].startswith('Downloading: "file://')
    assert torch.hub.get_dir() == before


def test_download_is_off_by_default():
    with pytest.raises(Unavailable):
        topic.hub_download()
