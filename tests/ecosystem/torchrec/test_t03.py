"""Check that torchrec/03 shows what its comments claim about models and optimizers."""

from __future__ import annotations

import pytest

pytest.importorskip("torchrec")

import torch

from torch_tour.ecosystem.torchrec import t03_models as topic


def test_random_rec_dataset_batches():
    facts = topic.random_rec_dataset(batch_size=4, ids_per_feature=2)["facts"]
    assert facts["isinstance(batch, Batch)"] is True
    assert facts["dense_features shape"] == (4, 3)
    assert facts["distinct bag lengths"] == [2]
    assert facts["batch 10 is batch 0"] is True
    assert abs(facts["label mean of 4096 samples"] - 0.5) < 0.05
    assert abs(facts["corr(dense feature, label)"]) < 0.05


def test_click_batch_layout_and_auc_helper():
    world = topic.make_world(rows=10)
    batch, prob = topic.click_batch(world, 32, torch.Generator().manual_seed(0))
    kjt = batch.sparse_features
    assert kjt.keys() == ["user", "item", "history"]
    assert kjt.stride() == 32
    assert kjt.length_per_key()[:2] == [32, 32]
    assert ((prob > 0) & (prob < 1)).all()
    labels = torch.tensor([0, 0, 1, 1])
    assert topic.auc(torch.tensor([0.1, 0.2, 0.3, 0.4]), labels) == 1.0
    assert topic.auc(torch.tensor([0.4, 0.3, 0.2, 0.1]), labels) == 0.0
    assert topic.auc(torch.tensor([0.1, 0.3, 0.2, 0.4]), labels) == 0.75


@pytest.mark.parametrize("kind", topic.MODELS)
def test_model_stages(kind):
    out = topic.model_anatomy(kind=kind, batch_size=8)
    facts = out["facts"]
    assert facts["stages by hand == model(...)"] is True
    assert out["stages"]["over_arch"] == (8, 1)
    assert out["stages"]["dense_arch"] == (8, 4)
    probability = kind == "SimpleDeepFMNN"
    assert facts["output is a probability (ends in Sigmoid)"] is probability
    if probability:
        low, high = facts["output range"]
        assert low > 0 and high < 1
    else:
        assert facts["DLRMTrain loss == BCE-with-logits"] is True
        assert facts["DLRM-family arches (SparseArch, DenseArch, OverArch)"] is True


def test_dlrm_interaction_is_pairwise_dots():
    out = topic.model_anatomy(kind="DLRM")
    assert out["facts"]["inter_arch == [dense, all pairwise dots]"] is True
    assert out["stages"]["sparse_arch"] == (8, 3, 4)
    # D + F + C(F, 2) = 4 + 3 + 3
    assert out["stages"]["inter_arch"] == (8, 10)
    assert out["parameters"]["inter_arch"] == 0
    assert out["facts"]["interaction"].startswith("InteractionArch")
    assert topic.model_anatomy(kind="DLRM_DCN")["facts"]["interaction"].startswith(
        "InteractionDCNArch"
    )


def test_rowwise_adagrad():
    out = topic.rowwise_optimizer(rows=100, dim=16)
    facts = out["facts"]
    assert facts["RowWiseAdagrad state shape"] == (100, 1)
    assert facts["Adagrad state shape"] == (100, 16)
    assert facts["step == p - lr * g / sqrt(mean(g^2 over the row))"] is True
    assert facts["untouched rows did not move"] is True
    assert facts["combined.state_dict() keys (by name)"] == [
        "sparse.t_item.weight",
        "dense.dense.weight",
    ]
    bytes_ = out["state bytes"]
    assert bytes_["Adagrad (one per weight)"] == 16 * bytes_["RowWiseAdagrad (one per row)"]


def test_warmup_uses_the_global_iteration():
    out = topic.warmup_schedules(warmup_iters=10, total_iters=50, lr=0.1)
    curves = out["curves"]
    for rates in curves.values():
        assert rates[0] == 0.0
        assert rates[10] == pytest.approx(0.1)
        # After the last stage the multiplier is 1 again.
        assert rates[-1] == pytest.approx(0.1)
    # Stage 2 starts at the global step 11: inv_sqrt gives 0.1 / sqrt(11), not 0.1.
    assert curves["INVSQRT"][11] == pytest.approx(0.1 / 11**0.5)
    assert curves["CONSTANT"][30] == pytest.approx(0.05)
    assert out["facts"]["warm-up state key"] == ["__warmup"]


@pytest.mark.parametrize("mode", ["NORM", "VALUE"])
def test_gradient_clipping(mode):
    facts = topic.gradient_clipping(max_gradient=1.0, mode=mode)["facts"]
    assert facts["== torch.nn.utils clipping"] is True
    assert facts["last_total_grad_norm"] == facts["norm before"]
    if mode == "NORM":
        assert facts["norm after"] == pytest.approx(1.0, abs=1e-3)
        assert facts["direction kept (cosine 1)"] == pytest.approx(1.0)
    else:
        assert facts["direction kept (cosine 1)"] < 1.0


def test_training_learns_and_leaves_threads_alone(tmp_path):
    from torch_tour import tb

    threads = torch.get_num_threads()
    result: dict = {}
    writer = tb.make_writer("torchrec/03", run="test", root=tmp_path)
    records = list(topic.train_click_model(steps=150, batch_size=128, writer=writer, result=result))
    writer.close()
    assert torch.get_num_threads() == threads
    assert len(records) == 150
    assert records[0].lr < records[-1].lr  # warm-up
    assert result["final eval AUC"] > records[0].metrics["eval_auc"]
    assert result["final eval AUC"] < result["oracle AUC (true probabilities)"]
    assert all(r.grad_norm >= 0 for r in records)
    assert any((tmp_path / "torchrec-03" / "test").iterdir())
