"""docs/coverage.md is the contract. These tests keep it and the code in step."""

from __future__ import annotations

import pytest

from torch_tour import coverage, registry

COV = coverage.load()
STABILITY_WORDS = (
    "stable",
    "beta",
    "prototype",
    "alpha",
    "experimental",
    "maintenance",
    "legacy",
    "deprecated",
    "varies",
    "retired",
    "not in",
)

# The 82 entries of the torch 2.15 "Reference API" sidebar, each with a phrase
# that must appear in the "Docs section" column of at least one row.
SIDEBAR = {
    "torch": "torch ›",
    "Aliases in torch.nn": "Aliases in torch.nn",
    "torch.nn": "torch.nn ›",
    "torch.nn.functional": "torch.nn.functional ›",
    "torch.Tensor": "torch.Tensor",
    "Tensor Attributes": "Tensor Attributes",
    "Tensor Views": "Tensor Views",
    "torch.amp": "torch.amp",
    "torch.autograd": "torch.autograd ›",
    "torch.library": "torch.library",
    "torch.accelerator": "torch.accelerator",
    "torch.cpu": "torch.cpu",
    "torch.cuda": "torch.cuda ›",
    "torch.cuda.memory": "Understanding CUDA Memory Usage",
    "torch.mps": "torch.mps",
    "torch.xpu": "torch.xpu",
    "torch.mtia": "torch.mtia",
    "torch.mtia.memory": "torch.mtia.memory",
    "torch.mtia.mtia_graph": "torch.mtia.mtia_graph",
    "Meta device": "Meta device",
    "torch.backends": "torch.backends",
    "torch.export": "torch.export",
    "torch.distributed": "torch.distributed ›",
    "torch.distributed.tensor": "torch.distributed.tensor",
    "torch.distributed.algorithms.join": "Generic Join Context Manager",
    "torch.distributed.elastic": "Torch Distributed Elastic",
    "torch.distributed.fsdp": "FullyShardedDataParallel",
    "torch.distributed.fsdp.fully_shard": "torch.distributed.fsdp.fully_shard",
    "torch.distributed.tensor.parallel": "torch.distributed.tensor.parallel",
    "torch.distributed.optim": "Distributed Optimizers",
    "torch.distributed.pipelining": "Pipeline Parallelism",
    "torch.distributed._symmetric_memory": "PyTorch Symmetric Memory",
    "torch.distributed.checkpoint": "torch.distributed.checkpoint",
    "torch.distributions": "torch.distributions",
    "torch.compiler": "torch.compiler",
    "torch.fft": "torch.fft",
    "torch.foreach": "torch.foreach",
    "torch.func": "torch.func",
    "torch.futures": "torch.futures",
    "torch.fx": "torch.fx",
    "torch.fx.experimental": "torch.fx.experimental",
    "torch.hub": "torch.hub",
    "torch.linalg": "torch.linalg",
    "torch.monitor": "torch.monitor",
    "torch.signal": "torch.signal",
    "torch.special": "torch.special",
    "torch.overrides": "torch.overrides",
    "torch.nativert": "torch.nativert",
    "torch.package": "torch.package",
    "torch.profiler": "torch.profiler",
    "torch.nn.init": "torch.nn.init",
    "torch.nn.attention": "torch.nn.attention",
    "torch.onnx": "torch.onnx",
    "torch.optim": "torch.optim ›",
    "Complex Numbers": "Complex Numbers",
    "DDP Communication Hooks": "DDP Communication Hooks",
    "Quantization": "Quantization",
    "Distributed RPC Framework": "Distributed RPC Framework",
    "torch.random": "torch.random",
    "torch.masked": "torch.masked",
    "torch.nested": "torch.nested",
    "torch.Size": "torch.Size",
    "torch.sparse": "torch.sparse",
    "torch.Storage": "torch.Storage",
    "torch.testing": "torch.testing",
    "torch.utils": "torch.utils ›",
    "Benchmark Utils": "Benchmark Utils",
    "torch.utils.checkpoint": "torch.utils.checkpoint",
    "torch.utils.cpp_extension": "torch.utils.cpp_extension",
    "torch.utils.data": "torch.utils.data",
    "torch.utils.deterministic": "torch.utils.deterministic",
    "JIT Utils": "JIT Utils",
    "torch.utils.dlpack": "torch.utils.dlpack",
    "torch.utils.mobile_optimizer": "torch.utils.mobile_optimizer",
    "torch.utils.model_zoo": "torch.utils.model_zoo",
    "torch.utils.tensorboard": "torch.utils.tensorboard",
    "torch.utils.module_tracker": "torch.utils.module_tracker",
    "Type Info": "Type Info",
    "torch.__config__": "torch.__config__",
    "torch.__future__": "torch.__future__",
    "torch._logging": "torch._logging",
    "Torch Environment Variables": "Torch Environment Variables",
}


def test_file_parses():
    assert len(COV.rows) > 300
    assert len(COV.topics) > 100
    assert len(COV.excluded) >= 15
    assert {row.library for row in COV.rows} == {
        "torch",
        "tensordict",
        "torchvision",
        "torchcodec",
        "torchaudio",
        "torchdata",
        "torchao",
        "executorch",
        "captum",
        "opacus",
        "torchrl",
        "torchrec",
    }


def test_every_row_is_decided():
    for row in COV.rows:
        assert row.status in ("covered", "skipped", "excluded"), f"{row.section}: {row.status}"
        if row.status == "skipped":
            assert row.note, f"{row.section}: a skipped row must say why"
        if row.stability:
            assert any(word in row.stability for word in STABILITY_WORDS), (
                f"{row.section}: {row.stability}"
            )


def test_sidebar_has_82_sections_and_each_has_a_row():
    assert len(SIDEBAR) == 82
    sections = [row.section for row in COV.rows if row.library == "torch"]
    missing = [name for name, phrase in SIDEBAR.items() if not any(phrase in s for s in sections)]
    assert not missing, f"sidebar sections without a row: {missing}"


def test_topic_ids_are_consistent():
    index = {t.id for t in COV.topics}
    assert len(index) == len(COV.topics), "duplicate ids in the topic index"
    referenced = {i for row in COV.rows for i in row.covered_by} | {
        i for e in COV.excluded for i in e.shown_in
    }
    assert referenced <= index, f"rows point to unknown topics: {sorted(referenced - index)}"
    assert index <= referenced, f"topics that cover nothing: {sorted(index - referenced)}"


def test_index_matches_the_code():
    built = {entry.topic.id: entry for entry in registry.all_topics()}
    index = {t.id: t for t in COV.topics}
    assert set(built) <= set(index), (
        f"topics missing from coverage.md: {sorted(set(built) - set(index))}"
    )
    for topic_id, row in index.items():
        assert row.status in ("planned", "done"), f"{topic_id}: {row.status}"
        if row.status == "done":
            assert topic_id in built, f"{topic_id} is marked done but has no module"
            entry = built[topic_id]
            assert entry.module_name.endswith(row.module), (
                f"{topic_id}: module is {entry.module_name}"
            )
            assert entry.topic.title == row.title, f"{topic_id}: title differs from coverage.md"
        else:
            assert topic_id not in built, f"{topic_id} exists but coverage.md still says planned"


@pytest.mark.parametrize("item", COV.excluded, ids=lambda e: e.api[:40])
def test_excluded_apis_name_a_replacement(item):
    assert item.replacement, f"{item.api}: no replacement given"
    assert item.shown_in, f"{item.api}: no topic shows the replacement"
