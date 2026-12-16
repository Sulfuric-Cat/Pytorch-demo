"""torchrec/03 · Models and training.

torchrec ships reference click-through-rate models: DLRM (embeddings, an MLP
for the dense features, pairwise dot products between all of them, a top MLP),
DLRM_DCN (a cross network instead of dot products) and SimpleDeepFMNN. They
train like any nn.Module, but recommender optimizers differ: embedding tables
are huge and each batch touches a few rows, so torchrec keeps one optimizer
state per row (RowWiseAdagrad) and combines several keyed optimizers, with
warm-up and gradient clipping as wrappers. The topic trains the models on
synthetic clicks with a known answer, so the best possible AUC is known too.

Docs: https://meta-pytorch.org/torchrec/
      https://docs.pytorch.org/tutorials/intermediate/torchrec_intro_tutorial.html
      https://arxiv.org/abs/1906.00091
"""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from torch_tour import training
from torch_tour.ecosystem.torchrec.t01_sparse import import_torchrec
from torch_tour.registry import Api, Topic, demo

jagged = import_torchrec("torchrec.sparse.jagged_tensor")
configs = import_torchrec("torchrec.modules.embedding_configs")
modules = import_torchrec("torchrec.modules.embedding_modules")
dlrm = import_torchrec("torchrec.models.dlrm")
deepfm_models = import_torchrec("torchrec.models.deepfm")
datasets = import_torchrec("torchrec.datasets.random")
data_utils = import_torchrec("torchrec.datasets.utils")
keyed = import_torchrec("torchrec.optim.keyed")
rowwise = import_torchrec("torchrec.optim.rowwise_adagrad")
warmup = import_torchrec("torchrec.optim.warmup")
clipping = import_torchrec("torchrec.optim.clipping")

_SRC = "https://github.com/meta-pytorch/torchrec/blob/v1.10.0/torchrec/"


def _src(name: str, file: str) -> Api:
    """An API the docs site does not document: link its source file instead."""
    return Api(name, url=_SRC + file)


TOPIC = Topic(
    id="torchrec/03",
    title="Models and training",
    summary=(
        "RandomRecDataset and its Batch, the anatomy of DLRM, DLRM_DCN, DLRM_Projection "
        "and SimpleDeepFMNN, keyed optimizers with row-wise Adagrad, warm-up schedules and "
        "gradient clipping, and a training run on synthetic clicks with live loss and AUC."
    ),
    requires=("lib:torchrec",),
    apis=(
        _src("torchrec.datasets.random.RandomRecDataset", "datasets/random.py"),
        _src("torchrec.datasets.utils.Batch", "datasets/utils.py"),
        _src("torchrec.models.dlrm.DLRM", "models/dlrm.py"),
        _src("torchrec.models.dlrm.DLRM_DCN", "models/dlrm.py"),
        _src("torchrec.models.dlrm.DLRM_Projection", "models/dlrm.py"),
        _src("torchrec.models.dlrm.DLRMTrain", "models/dlrm.py"),
        _src("torchrec.models.dlrm.SparseArch", "models/dlrm.py"),
        _src("torchrec.models.dlrm.DenseArch", "models/dlrm.py"),
        _src("torchrec.models.dlrm.InteractionArch", "models/dlrm.py"),
        _src("torchrec.models.dlrm.InteractionDCNArch", "models/dlrm.py"),
        _src("torchrec.models.dlrm.OverArch", "models/dlrm.py"),
        _src("torchrec.models.deepfm.SimpleDeepFMNN", "models/deepfm.py"),
        _src("torchrec.models.deepfm.FMInteractionArch", "models/deepfm.py"),
        _src("torchrec.optim.keyed.KeyedOptimizer", "optim/keyed.py"),
        _src("torchrec.optim.keyed.KeyedOptimizerWrapper", "optim/keyed.py"),
        _src("torchrec.optim.keyed.CombinedOptimizer", "optim/keyed.py"),
        _src("torchrec.optim.keyed.OptimizerWrapper", "optim/keyed.py"),
        _src("torchrec.optim.rowwise_adagrad.RowWiseAdagrad", "optim/rowwise_adagrad.py"),
        _src("torchrec.optim.warmup.WarmupOptimizer", "optim/warmup.py"),
        _src("torchrec.optim.warmup.WarmupStage", "optim/warmup.py"),
        _src("torchrec.optim.warmup.WarmupPolicy", "optim/warmup.py"),
        _src("torchrec.optim.clipping.GradientClippingOptimizer", "optim/clipping.py"),
        _src("torchrec.optim.clipping.GradientClipping", "optim/clipping.py"),
    ),
    docs=(
        "https://docs.pytorch.org/tutorials/intermediate/torchrec_intro_tutorial.html",
        "https://arxiv.org/abs/1906.00091",
        "https://arxiv.org/abs/2008.13535",
        "https://github.com/meta-pytorch/torchrec/tree/v1.10.0/examples",
    ),
)

KEYS = ("user", "item", "history")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@demo("RandomRecDataset: what a batch looks like")
def random_rec_dataset(
    batch_size: int = 4, ids_per_feature: int = 3, num_dense: int = 3, seed: int = 0
) -> dict[str, Any]:
    """The synthetic dataset torchrec uses for benchmarks and smoke tests.

    Every item is a `Batch` of dense features, a KeyedJaggedTensor of sparse
    features and labels, which is the input contract of the reference models.
    Its labels are coin flips independent of the features: fine for measuring
    speed, useless for learning. It also pre-generates 10 batches by default
    and then cycles through them.
    """
    dataset = datasets.RandomRecDataset(
        keys=list(KEYS),
        batch_size=batch_size,
        hash_size=100,
        ids_per_feature=ids_per_feature,
        num_dense=num_dense,
        manual_seed=seed,
        num_batches=12,
    )
    batches = list(dataset)
    first = batches[0]
    big = datasets.RandomRecDataset(
        keys=["a"], batch_size=4096, hash_size=100, num_dense=1, manual_seed=seed, num_batches=1
    )
    sample = next(iter(big))
    return {
        "dense_features": first.dense_features,
        "sparse_features": {
            key: jt.to_dense() for key, jt in first.sparse_features.to_dict().items()
        },
        "labels": first.labels,
        "facts": {
            "type(batch)": type(first).__name__,
            "isinstance(batch, Batch)": isinstance(first, data_utils.Batch),
            "len(dataset) (num_batches)": len(dataset),
            "dense_features shape": tuple(first.dense_features.shape),
            "sparse keys": first.sparse_features.keys(),
            # min_ids_per_feature defaults to ids_per_feature: every bag is full.
            "distinct bag lengths": sorted(set(first.sparse_features.lengths().tolist())),
            "labels dtype": str(first.labels.dtype),
            # Only 10 batches are generated; batch 10 is batch 0 again.
            "batch 10 is batch 0": batches[10] is batches[0],
            "label mean of 4096 samples": round(float(sample.labels.float().mean()), 3),
            "corr(dense feature, label)": round(
                float(
                    torch.corrcoef(
                        torch.stack([sample.dense_features[:, 0], sample.labels.float()])
                    )[0, 1]
                ),
                3,
            ),
            "Batch.to('cpu') keeps the type": type(first.to(torch.device("cpu"))).__name__,
        },
    }


@dataclass
class ClickWorld:
    """The hidden truth behind the synthetic clicks: latent vectors per id."""

    users: torch.Tensor
    items: torch.Tensor
    dense_weight: torch.Tensor
    bias: float


def make_world(rows: int = 60, dim: int = 4, num_dense: int = 4, seed: int = 0) -> ClickWorld:
    g = torch.Generator().manual_seed(seed)
    return ClickWorld(
        users=torch.randn(rows, dim, generator=g),
        items=torch.randn(rows, dim, generator=g),
        dense_weight=torch.randn(num_dense, generator=g) * 0.5,
        bias=-0.5,
    )


def click_batch(
    world: ClickWorld, batch_size: int, generator: torch.Generator
) -> tuple[Any, torch.Tensor]:
    """One Batch of synthetic clicks plus the true click probabilities.

    The click logit is <user, item> + 0.5 <mean of history items, item> +
    dense . w + bias: exactly the kind of pairwise interaction DLRM's dot
    products can represent, so a model can get close to the oracle.
    """
    rows = world.users.shape[0]
    user = torch.randint(0, rows, (batch_size,), generator=generator)
    item = torch.randint(0, rows, (batch_size,), generator=generator)
    history_len = torch.randint(0, 5, (batch_size,), generator=generator)
    history = torch.randint(0, rows, (int(history_len.sum()),), generator=generator)
    dense = torch.randn(batch_size, world.dense_weight.numel(), generator=generator)

    offsets = torch.cat([torch.zeros(1, dtype=torch.long), history_len.cumsum(0)])
    sample_of = torch.repeat_interleave(torch.arange(batch_size), history_len)
    history_sum = torch.zeros(batch_size, world.items.shape[1]).index_add_(
        0, sample_of, world.items[history]
    )
    history_mean = history_sum / history_len.clamp(min=1).unsqueeze(1)
    logit = (
        (world.users[user] * world.items[item]).sum(1)
        + 0.5 * (history_mean * world.items[item]).sum(1)
        + dense @ world.dense_weight
        + world.bias
    )
    prob = torch.sigmoid(logit)
    labels = torch.bernoulli(prob, generator=generator)
    sparse = jagged.KeyedJaggedTensor.from_offsets_sync(
        keys=list(KEYS),
        values=torch.cat([user, item, history]),
        offsets=torch.cat(
            [
                torch.arange(2 * batch_size),
                2 * batch_size + offsets,
            ]
        ),
    )
    return data_utils.Batch(dense_features=dense, sparse_features=sparse, labels=labels), prob


def auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Area under the ROC curve: the chance a random click outranks a random non-click.

    Computed from ranks (Mann-Whitney U), which is exact when scores do not tie.
    torchrec/04 computes the same number with torchrec.metrics.
    """
    order = scores.argsort()
    ranks = torch.empty_like(order, dtype=torch.float64)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=torch.float64)
    positive = labels.bool()
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def build_model(
    kind: str = "DLRM", rows: int = 60, dim: int = 4, num_dense: int = 4, seed: int = 0
) -> nn.Module:
    """One of the reference models over three sparse features of the same dimension.

    DLRM needs every table to share one embedding dimension, because the dense
    features are projected into the same space and everything is compared by
    dot products. The last dense layer must therefore output `dim`.
    """
    torch.manual_seed(seed)
    tables = [
        configs.EmbeddingBagConfig(
            name=f"t_{key}", embedding_dim=dim, num_embeddings=rows, feature_names=[key]
        )
        for key in ("user", "item")
    ]
    # History and the candidate item share the item table (see torchrec/02).
    tables[1].feature_names.append("history")
    ebc = modules.EmbeddingBagCollection(tables=tables)
    if kind == "DLRM":
        return dlrm.DLRM(
            embedding_bag_collection=ebc,
            dense_in_features=num_dense,
            dense_arch_layer_sizes=[16, dim],
            over_arch_layer_sizes=[16, 1],
        )
    if kind == "DLRM_DCN":
        return dlrm.DLRM_DCN(
            embedding_bag_collection=ebc,
            dense_in_features=num_dense,
            dense_arch_layer_sizes=[16, dim],
            over_arch_layer_sizes=[16, 1],
            dcn_num_layers=2,
            dcn_low_rank_dim=4,
        )
    if kind == "DLRM_Projection":
        return dlrm.DLRM_Projection(
            embedding_bag_collection=ebc,
            dense_in_features=num_dense,
            dense_arch_layer_sizes=[16, dim],
            over_arch_layer_sizes=[16, 1],
            interaction_branch1_layer_sizes=[8, 2 * dim],
            interaction_branch2_layer_sizes=[8, 2 * dim],
        )
    if kind == "SimpleDeepFMNN":
        return deepfm_models.SimpleDeepFMNN(
            num_dense_features=num_dense,
            embedding_bag_collection=ebc,
            hidden_layer_size=16,
            deep_fm_dimension=8,
        )
    raise ValueError(f"unknown model {kind!r}")


MODELS = ("DLRM", "DLRM_DCN", "DLRM_Projection", "SimpleDeepFMNN")


def outputs_probability(model: nn.Module) -> bool:
    """SimpleDeepFMNN ends in a Sigmoid (despite its docstring saying "logits")."""
    return isinstance(model, deepfm_models.SimpleDeepFMNN)


@demo("Inside the models: what each stage outputs")
def model_anatomy(kind: str = "DLRM", batch_size: int = 8, seed: int = 0) -> dict[str, Any]:
    """Run each stage of a reference model by hand and record its output shape.

    All four models share the same plan: a SparseArch pools each sparse feature
    to one vector, a DenseArch maps the dense features into the same space, an
    interaction arch combines them, and an OverArch maps the result to one
    score. They differ in the interaction, and that is where the modelling
    assumptions live.
    """
    model = build_model(kind, seed=seed).eval()
    world = make_world(seed=seed)
    batch, _ = click_batch(world, batch_size, torch.Generator().manual_seed(seed))
    stages: dict[str, tuple[int, ...]] = {}
    facts: dict[str, Any] = {}
    with torch.no_grad():
        dense = model.dense_arch(batch.dense_features)
        sparse = model.sparse_arch(batch.sparse_features)
        stages["dense_arch"] = tuple(dense.shape)
        # DLRM's SparseArch returns (B, F, D); DeepFM's keeps the KeyedTensor.
        pooled = sparse.values() if isinstance(sparse, jagged.KeyedTensor) else sparse
        stages["sparse_arch"] = tuple(pooled.shape)
        mixed = model.inter_arch(dense_features=dense, sparse_features=sparse)
        stages["inter_arch"] = tuple(mixed.shape)
        out = model.over_arch(mixed)
        stages["over_arch"] = tuple(out.shape)
        full = model(batch.dense_features, batch.sparse_features)
        facts["stages by hand == model(...)"] = bool(torch.allclose(out, full, atol=1e-6))
        facts["output range"] = (round(float(full.min()), 3), round(float(full.max()), 3))
        facts["output is a probability (ends in Sigmoid)"] = outputs_probability(model)
        if kind == "DLRM":
            # InteractionArch: dot products of every pair among (dense, f_1..f_F),
            # appended to the dense vector: D + F + F*(F-1)/2 numbers.
            stacked = torch.cat([dense.unsqueeze(1), sparse], dim=1)
            gram = stacked @ stacked.transpose(1, 2)
            i, j = torch.triu_indices(stacked.shape[1], stacked.shape[1], offset=1)
            manual = torch.cat([dense, gram[:, i, j]], dim=1)
            facts["inter_arch == [dense, all pairwise dots]"] = bool(
                torch.allclose(mixed, manual, atol=1e-5)
            )
            d, f = dense.shape[1], sparse.shape[1]
            facts["interaction width D + F + C(F,2)"] = f"{d} + {f} + {math.comb(f, 2)}"
    if kind != "SimpleDeepFMNN":
        # DLRMTrain adds the loss: it returns (loss, (loss, logits, labels)).
        loss, (_, logits, _labels) = dlrm.DLRMTrain(model)(batch)
        facts["DLRMTrain loss == BCE-with-logits"] = bool(
            torch.allclose(
                loss, F.binary_cross_entropy_with_logits(logits, batch.labels.float()), atol=1e-6
            )
        )
    arch_types = {
        name: type(getattr(model, name)).__name__
        for name in ("sparse_arch", "dense_arch", "inter_arch", "over_arch")
    }
    params = {
        name: sum(p.numel() for p in getattr(model, name).parameters())
        for name in ("sparse_arch", "dense_arch", "inter_arch", "over_arch")
    }
    # The interaction is the one part that differs between the DLRM variants.
    interactions = {
        "InteractionArch (pairwise dots)": dlrm.InteractionArch,
        "InteractionDCNArch (cross network)": dlrm.InteractionDCNArch,
        "FMInteractionArch (FM + DeepFM)": deepfm_models.FMInteractionArch,
    }
    facts["interaction"] = next(
        (name for name, cls in interactions.items() if isinstance(model.inter_arch, cls)),
        type(model.inter_arch).__name__,
    )
    facts["DLRM-family arches (SparseArch, DenseArch, OverArch)"] = all(
        isinstance(getattr(model, name), cls)
        for name, cls in (
            ("sparse_arch", dlrm.SparseArch),
            ("dense_arch", dlrm.DenseArch),
            ("over_arch", dlrm.OverArch),
        )
    )
    return {"stages": stages, "types": arch_types, "parameters": params, "facts": facts}


# ---------------------------------------------------------------------------
# Optimizers
# ---------------------------------------------------------------------------


@demo("Row-wise Adagrad and keyed optimizers")
def rowwise_optimizer(rows: int = 1000, dim: int = 64, lr: float = 0.1, seed: int = 0) -> dict:
    """One accumulator per embedding row instead of one per weight.

    Adagrad divides each step by the root of the summed squared gradients. For
    a table with `dim` columns, RowWiseAdagrad keeps the mean over the row
    instead: `dim` times less optimizer memory, which matters when tables have
    billions of rows. The step it takes is checked against the formula here.
    """
    g = torch.Generator().manual_seed(seed)
    table = nn.Parameter(torch.randn(rows, dim, generator=g))
    dense = nn.Parameter(torch.randn(dim, generator=g))
    grad = torch.zeros(rows, dim)
    # Only 5 rows are looked up in this batch: sparse gradients by nature.
    touched = torch.randperm(rows, generator=g)[:5]
    grad[touched] = torch.randn(5, dim, generator=g)
    before = table.detach().clone()

    # Keyed optimizers address state by parameter *name*, which is what lets a
    # sharded model save and reload optimizer state when tables move.
    sparse_opt = keyed.KeyedOptimizerWrapper(
        {"t_item.weight": table}, lambda params: rowwise.RowWiseAdagrad(params, lr=lr)
    )
    dense_opt = keyed.KeyedOptimizerWrapper(
        {"dense.weight": dense}, lambda params: torch.optim.Adagrad(params, lr=lr)
    )
    combined = keyed.CombinedOptimizer([("sparse", sparse_opt), ("dense", dense_opt)])
    table.grad, dense.grad = grad.clone(), torch.ones(dim)
    combined.step()

    expected_sum = grad.pow(2).mean(dim=1, keepdim=True)
    expected = before - lr * grad / (expected_sum.sqrt() + 1e-10)
    row_state = sparse_opt.state[table]["sum"]
    plain = torch.optim.Adagrad([nn.Parameter(before.clone())], lr=lr)
    plain.param_groups[0]["params"][0].grad = grad.clone()
    plain.step()
    full_state = next(iter(plain.state.values()))["sum"]
    state_keys = list(combined.state_dict()["state"])
    return {
        "state bytes": {
            "Adagrad (one per weight)": full_state.numel() * full_state.element_size(),
            "RowWiseAdagrad (one per row)": row_state.numel() * row_state.element_size(),
        },
        "facts": {
            "RowWiseAdagrad state shape": tuple(row_state.shape),
            "Adagrad state shape": tuple(full_state.shape),
            "step == p - lr * g / sqrt(mean(g^2 over the row))": bool(
                torch.allclose(table.detach(), expected, atol=1e-6)
            ),
            "untouched rows did not move": bool(
                torch.equal(
                    table.detach()[~torch.isin(torch.arange(rows), touched)],
                    before[~torch.isin(torch.arange(rows), touched)],
                )
            ),
            "isinstance(combined, KeyedOptimizer)": isinstance(combined, keyed.KeyedOptimizer),
            "combined.state_dict() keys (by name)": state_keys,
            "param_groups": len(combined.param_groups),
        },
    }


SCHEDULES = ("LINEAR", "CONSTANT", "POLY", "STEP", "INVSQRT", "COSINE_ANNEALING_WARM_RESTARTS")


@demo("WarmupOptimizer: learning-rate stages")
def warmup_schedules(
    warmup_iters: int = 20, total_iters: int = 100, lr: float = 0.1
) -> dict[str, Any]:
    """The learning rate WarmupOptimizer sets at each step, for every policy.

    Each run has two stages: a linear warm-up from 0 to `lr`, then the chosen
    policy until `total_iters`. Two behaviours are easy to miss. Every stage
    evaluates its formula at the *global* iteration, not at the iteration since
    the stage began, so the second stage can start with a jump. And after the
    last stage the multiplier returns to 1 (the full `lr`).
    """
    policy = warmup.WarmupPolicy
    settings = {
        "LINEAR": {"value": 0.1},
        "CONSTANT": {"value": 0.5},
        "POLY": {"value": 2.0},
        "STEP": {"value": 0.5, "decay_iters": 20},
        "INVSQRT": {},
        "COSINE_ANNEALING_WARM_RESTARTS": {"value": 0.1, "sgdr_period": 30},
    }
    curves: dict[str, list[float]] = {}
    for name in SCHEDULES:
        param = nn.Parameter(torch.zeros(1))
        base = keyed.KeyedOptimizerWrapper(
            {"p": param}, lambda params: torch.optim.SGD(params, lr=lr)
        )
        stages = [
            warmup.WarmupStage(policy=policy.LINEAR, max_iters=warmup_iters, value=0.0),
            warmup.WarmupStage(policy=policy[name], max_iters=total_iters, **settings[name]),
        ]
        opt = warmup.WarmupOptimizer(base, stages, lr=lr)
        rates = []
        for _ in range(total_iters + 20):
            rates.append(opt.param_groups[0]["lr"])
            param.grad = torch.zeros(1)
            opt.step()
        curves[name] = rates
    # The stage and iteration live in the state of a placeholder parameter.
    state = opt.state_dict()["state"]
    return {
        "curves": curves,
        "facts": {
            "settings of stage 2": settings,
            "warm-up state key": list(state),
            "isinstance(WarmupOptimizer, OptimizerWrapper)": isinstance(
                opt, keyed.OptimizerWrapper
            ),
            "lr after the last stage": curves["POLY"][-1],
        },
    }


@demo("GradientClippingOptimizer")
def gradient_clipping(max_gradient: float = 1.0, mode: str = "NORM", seed: int = 0) -> dict:
    """Clip gradients inside the optimizer step, so callers cannot forget it.

    NORM rescales all gradients together when their global L2 norm exceeds
    `max_gradient` (the direction is kept); VALUE clamps every element on its
    own (the direction changes). With `track_grad_norm=True` the optimizer
    also reports the norm it saw.
    """
    g = torch.Generator().manual_seed(seed)
    params = {f"w{i}": nn.Parameter(torch.zeros(4)) for i in range(3)}
    grads = {name: torch.randn(4, generator=g) * 3 for name in params}
    for name, p in params.items():
        p.grad = grads[name].clone()
    base = keyed.KeyedOptimizerWrapper(params, lambda ps: torch.optim.SGD(ps, lr=1.0))
    opt = clipping.GradientClippingOptimizer(
        base,
        clipping=clipping.GradientClipping[mode],
        max_gradient=max_gradient,
        track_grad_norm=True,
    )
    opt.step()
    applied = torch.cat([-p.detach() for p in params.values()])  # SGD, lr 1: step = -grad
    raw = torch.cat(list(grads.values()))
    if mode == "NORM":
        reference = raw * min(1.0, max_gradient / (float(raw.norm()) + 1e-6))
    else:
        reference = raw.clamp(-max_gradient, max_gradient)
    cosine = float(F.cosine_similarity(applied, raw, dim=0))
    return {
        "raw": raw,
        "applied": applied,
        "facts": {
            "norm before": round(float(raw.norm()), 4),
            "norm after": round(float(applied.norm()), 4),
            "last_total_grad_norm": round(float(opt.last_total_grad_norm), 4),
            "== torch.nn.utils clipping": bool(torch.allclose(applied, reference, atol=1e-5)),
            "direction kept (cosine 1)": round(cosine, 4),
        },
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def single_thread() -> Iterator[None]:
    """Run tiny models on one intra-op thread, and restore the setting afterwards.

    For layers this small, splitting each kernel across threads costs more in
    synchronisation than it saves; on a busy machine a step went from about
    4 ms to 150 ms with four threads.
    """
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def make_optimizer(model: nn.Module, lr: float, warmup_iters: int, clip: float) -> Any:
    """Row-wise Adagrad for the tables, Adam with warm-up for the rest, clipped.

    WarmupOptimizer writes one learning rate into *every* param group it
    wraps, so it wraps only the dense optimizer; the embedding optimizer keeps
    its own rate. CombinedOptimizer then steps both, and the clipping wrapper
    sees all gradients at once.
    """
    named = dict(model.named_parameters())
    sparse = {n: p for n, p in named.items() if "embedding_bags" in n}
    dense = {n: p for n, p in named.items() if n not in sparse}
    sparse_opt = keyed.KeyedOptimizerWrapper(
        sparse, lambda params: rowwise.RowWiseAdagrad(params, lr=lr * 10)
    )
    dense_opt = warmup.WarmupOptimizer(
        keyed.KeyedOptimizerWrapper(dense, lambda params: torch.optim.Adam(params, lr=lr)),
        stages=[
            warmup.WarmupStage(
                policy=warmup.WarmupPolicy.LINEAR, max_iters=max(warmup_iters, 1), value=0.1
            )
        ],
        lr=lr,
    )
    combined = keyed.CombinedOptimizer([("sparse", sparse_opt), ("dense", dense_opt)])
    return clipping.GradientClippingOptimizer(
        combined,
        clipping=clipping.GradientClipping.NORM,
        max_gradient=clip,
        track_grad_norm=True,
    )


@demo("Training on synthetic clicks", slow=True, fast={"steps": 15, "batch_size": 64})
def train_click_model(
    kind: str = "DLRM",
    steps: int = 500,
    batch_size: int = 256,
    lr: float = 0.01,
    warmup_iters: int = 30,
    clip: float = 5.0,
    eval_every: int = 10,
    seed: int = 0,
    writer: Any = None,
    result: dict[str, Any] | None = None,
) -> Iterator[training.Step]:
    """Train a reference model and yield loss, learning rate, gradient norm and AUC.

    The clicks come from `click_batch`, whose true probabilities are known, so
    the held-out AUC of those probabilities ("oracle AUC") is the ceiling any
    model can reach. A fresh batch every step means no sample is seen twice.
    """
    world = make_world(seed=seed)
    data_g = torch.Generator().manual_seed(seed + 1)
    eval_batch, eval_prob = click_batch(world, 4096, torch.Generator().manual_seed(seed + 2))
    oracle = auc(eval_prob, eval_batch.labels)
    model = build_model(kind, seed=seed)
    optimizer = make_optimizer(model, lr, warmup_iters, clip)
    probability = outputs_probability(model)

    def loss_fn(out: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # SimpleDeepFMNN already applies a Sigmoid; the DLRMs return logits.
        if probability:
            return F.binary_cross_entropy(out.squeeze(-1).clamp(1e-6, 1 - 1e-6), labels)
        return F.binary_cross_entropy_with_logits(out.squeeze(-1), labels)

    def evaluate() -> float:
        model.eval()
        with torch.no_grad():
            scores = model(eval_batch.dense_features, eval_batch.sparse_features).squeeze(-1)
        model.train()
        return auc(scores, eval_batch.labels)

    with single_thread():
        start = time.perf_counter()
        eval_auc = evaluate()
        model.train()
        for step in range(1, steps + 1):
            batch, _ = click_batch(world, batch_size, data_g)
            optimizer.zero_grad()
            loss = loss_fn(model(batch.dense_features, batch.sparse_features), batch.labels)
            loss.backward()
            optimizer.step()
            if step % eval_every == 0 or step == steps:
                eval_auc = evaluate()
            record = training.Step(
                step=step,
                loss=float(loss.detach()),
                # The dense optimizer's rate, which follows the warm-up schedule.
                lr=float(list(optimizer.param_groups)[-1]["lr"]),
                grad_norm=float(optimizer.last_total_grad_norm),
                seconds=time.perf_counter() - start,
                metrics={"eval_auc": eval_auc, "oracle_auc": oracle},
            )
            if writer is not None:
                writer.add_scalar("train/loss", record.loss, step)
                writer.add_scalar("train/lr", record.lr, step)
                writer.add_scalar("train/grad_norm", record.grad_norm, step)
                writer.add_scalar("eval/auc", eval_auc, step)
            yield record
    if writer is not None:
        writer.flush()
    if result is not None:
        result.update(
            {
                "model": kind,
                "parameters": sum(p.numel() for p in model.parameters()),
                "final eval AUC": round(eval_auc, 4),
                "oracle AUC (true probabilities)": round(oracle, 4),
                "eval click rate": round(float(eval_batch.labels.mean()), 4),
                "optimizer state keys (first 3)": list(optimizer.state_dict()["state"])[:3],
            }
        )
