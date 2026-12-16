"""torchrec/02 · Embedding modules.

Recommendation models spend almost all their parameters on embedding tables:
one row per user, item or category id. torchrec describes every table with a
config, groups the tables of a model into one EmbeddingBagCollection (pooled,
one vector per feature and sample) or EmbeddingCollection (one vector per id),
and feeds them a KeyedJaggedTensor. That grouping is what later lets the
planner shard tables across devices. The topic checks each module against a
plain `nn.EmbeddingBag` computation and then looks at the layers that combine
the embeddings: feature processors, managed collisions, MLP, CrossNet, FM.

Docs: https://meta-pytorch.org/torchrec/modules-api-reference.html
      https://docs.pytorch.org/tutorials/intermediate/torchrec_intro_tutorial.html
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from torch_tour.ecosystem.torchrec.t01_sparse import import_torchrec
from torch_tour.registry import Api, Topic, demo

jagged = import_torchrec("torchrec.sparse.jagged_tensor")
configs = import_torchrec("torchrec.modules.embedding_configs")
modules = import_torchrec("torchrec.modules.embedding_modules")
fp = import_torchrec("torchrec.modules.feature_processor_")
fp_modules = import_torchrec("torchrec.modules.fp_embedding_modules")
mc = import_torchrec("torchrec.modules.mc_modules")
mc_modules = import_torchrec("torchrec.modules.mc_embedding_modules")
mlp = import_torchrec("torchrec.modules.mlp")
crossnet = import_torchrec("torchrec.modules.crossnet")
deepfm = import_torchrec("torchrec.modules.deepfm")
activation = import_torchrec("torchrec.modules.activation")

_SRC = "https://github.com/meta-pytorch/torchrec/blob/v1.10.0/torchrec/modules/"


def _src(name: str, file: str) -> Api:
    """An API the docs site does not document: link its source file instead."""
    return Api(name, url=_SRC + file)


TOPIC = Topic(
    id="torchrec/02",
    title="Embedding modules",
    summary=(
        "Table configs and pooling, EmbeddingBagCollection and EmbeddingCollection checked "
        "against nn.EmbeddingBag, weighted features and learnable position weights, managed "
        "collisions for unbounded id spaces, and the interaction modules MLP, CrossNet "
        "(four variants), FactorizationMachine and DeepFM."
    ),
    requires=("lib:torchrec",),
    apis=(
        Api("torchrec.modules.embedding_configs.BaseEmbeddingConfig"),
        Api("torchrec.modules.embedding_configs.EmbeddingBagConfig"),
        Api("torchrec.modules.embedding_configs.EmbeddingConfig"),
        _src("torchrec.modules.embedding_configs.PoolingType", "embedding_configs.py"),
        _src("torchrec.modules.embedding_configs.DataType", "embedding_configs.py"),
        _src("torchrec.modules.embedding_configs.data_type_to_dtype", "embedding_configs.py"),
        Api("torchrec.modules.embedding_modules.EmbeddingBagCollection"),
        Api("torchrec.modules.embedding_modules.EmbeddingBagCollection.embedding_bag_configs"),
        Api("torchrec.modules.embedding_modules.EmbeddingBagCollection.is_weighted"),
        Api("torchrec.modules.embedding_modules.EmbeddingBagCollection.device"),
        Api("torchrec.modules.embedding_modules.EmbeddingBagCollection.reset_parameters"),
        Api("torchrec.modules.embedding_modules.EmbeddingCollection"),
        Api("torchrec.modules.embedding_modules.EmbeddingCollection.embedding_configs"),
        Api("torchrec.modules.embedding_modules.EmbeddingCollection.embedding_dim"),
        Api("torchrec.modules.embedding_modules.EmbeddingCollection.embedding_names_by_table"),
        Api("torchrec.modules.embedding_modules.EmbeddingCollection.need_indices"),
        _src(
            "torchrec.modules.feature_processor_.PositionWeightedModuleCollection",
            "feature_processor_.py",
        ),
        _src(
            "torchrec.modules.fp_embedding_modules.FeatureProcessedEmbeddingBagCollection",
            "fp_embedding_modules.py",
        ),
        _src("torchrec.modules.mc_modules.MCHManagedCollisionModule", "mc_modules.py"),
        _src("torchrec.modules.mc_modules.ManagedCollisionCollection", "mc_modules.py"),
        _src("torchrec.modules.mc_modules.LFU_EvictionPolicy", "mc_modules.py"),
        _src("torchrec.modules.mc_modules.LRU_EvictionPolicy", "mc_modules.py"),
        _src("torchrec.modules.mc_modules.DistanceLFU_EvictionPolicy", "mc_modules.py"),
        _src(
            "torchrec.modules.mc_embedding_modules.ManagedCollisionEmbeddingBagCollection",
            "mc_embedding_modules.py",
        ),
        _src(
            "torchrec.modules.mc_embedding_modules.ManagedCollisionEmbeddingCollection",
            "mc_embedding_modules.py",
        ),
        _src("torchrec.modules.mlp.MLP", "mlp.py"),
        _src("torchrec.modules.mlp.Perceptron", "mlp.py"),
        _src("torchrec.modules.activation.SwishLayerNorm", "activation.py"),
        _src("torchrec.modules.crossnet.CrossNet", "crossnet.py"),
        _src("torchrec.modules.crossnet.LowRankCrossNet", "crossnet.py"),
        _src("torchrec.modules.crossnet.VectorCrossNet", "crossnet.py"),
        _src("torchrec.modules.crossnet.LowRankMixtureCrossNet", "crossnet.py"),
        _src("torchrec.modules.deepfm.FactorizationMachine", "deepfm.py"),
        _src("torchrec.modules.deepfm.DeepFM", "deepfm.py"),
    ),
    docs=(
        "https://meta-pytorch.org/torchrec/modules-api-reference.html",
        "https://docs.pytorch.org/tutorials/intermediate/torchrec_intro_tutorial.html",
        "https://arxiv.org/abs/2008.13535",
        "https://arxiv.org/abs/1703.04247",
    ),
)


def _batch() -> Any:
    """Three features for 3 samples; "history" is multi-hot and sample 1 has none."""
    return jagged.KeyedJaggedTensor.from_lengths_sync(
        keys=["user", "item", "history"],
        values=torch.tensor([1, 2, 3, 5, 7, 6, 4, 9, 8, 7, 2]),
        lengths=torch.tensor([1, 1, 1, 1, 1, 1, 3, 0, 2]),
    )


def _reference_bag(weight: torch.Tensor, jt: Any, mode: str) -> torch.Tensor:
    """What nn.EmbeddingBag computes for one feature: the plain-PyTorch reference."""
    offsets = jt.offsets()[:-1]
    return F.embedding_bag(jt.values(), weight, offsets.long(), mode=mode)


# ---------------------------------------------------------------------------
# EmbeddingBagCollection
# ---------------------------------------------------------------------------


@demo("EmbeddingBagCollection: configs, pooling and a shared table")
def embedding_bag_collection(
    pooling: str = "SUM", share_item_table: bool = True, dim: int = 4, seed: int = 0
) -> dict[str, Any]:
    """Look up and pool three features, then redo it with `F.embedding_bag`.

    A table is named by its config; `feature_names` lists the features that
    read it. With `share_item_table`, "item" (the candidate) and "history"
    (items clicked before) share one table: the same item gets the same vector
    in both roles, and the model has one item table to learn instead of two.
    """
    torch.manual_seed(seed)
    pool = configs.PoolingType[pooling]
    tables = [
        configs.EmbeddingBagConfig(
            name="user_table",
            embedding_dim=dim,
            num_embeddings=10,
            feature_names=["user"],
            pooling=pool,
        ),
        configs.EmbeddingBagConfig(
            name="item_table",
            embedding_dim=dim,
            num_embeddings=10,
            feature_names=["item", "history"] if share_item_table else ["item"],
            pooling=pool,
        ),
    ]
    if not share_item_table:
        tables.append(
            configs.EmbeddingBagConfig(
                name="history_table",
                embedding_dim=dim,
                num_embeddings=10,
                feature_names=["history"],
                pooling=pool,
            )
        )
    ebc = modules.EmbeddingBagCollection(tables=tables, device=torch.device("cpu"))
    kjt = _batch()
    out = ebc(kjt)  # a KeyedTensor: one (batch, dim) block per feature

    by_feature = kjt.to_dict()
    table_of = {f: t.name for t in ebc.embedding_bag_configs() for f in t.feature_names}
    mode = pooling.lower()
    matches = {
        feature: bool(
            torch.allclose(
                out[feature],
                _reference_bag(ebc.embedding_bags[table_of[feature]].weight, jt, mode),
                atol=1e-6,
            )
        )
        for feature, jt in by_feature.items()
    }
    # Default initialisation is uniform in +-sqrt(1 / num_embeddings).
    bound = math.sqrt(1 / tables[0].num_embeddings)
    weight = ebc.embedding_bags["user_table"].weight
    before = weight.detach().clone()
    ebc.reset_parameters()
    return {
        "values": out.values().detach(),
        "keys": out.keys(),
        "length_per_key": out.length_per_key(),
        "configs": [
            {
                "table": t.name,
                "rows x dim": f"{t.num_embeddings} x {t.embedding_dim}",
                "features": ", ".join(t.feature_names),
                "pooling": t.pooling.value,
                "data type": t.data_type.value,
            }
            for t in ebc.embedding_bag_configs()
        ],
        "facts": {
            f"== F.embedding_bag(mode='{mode}') per feature": matches,
            "tables (parameters)": list(ebc.embedding_bags),
            "state_dict keys": list(ebc.state_dict()),
            "parameters": sum(p.numel() for p in ebc.parameters()),
            "output type": type(out).__name__,
            "output shape (batch, sum of dims)": tuple(out.values().shape),
            "history of sample 1 (empty bag)": out["history"][1].tolist(),
            "is_weighted()": ebc.is_weighted(),
            "device": str(ebc.device),
            "isinstance(config, BaseEmbeddingConfig)": isinstance(
                tables[0], configs.BaseEmbeddingConfig
            ),
            "DataType.FP16 -> torch dtype": str(configs.data_type_to_dtype(configs.DataType.FP16)),
            f"init within +-sqrt(1/rows) = {bound:.3f}": bool(before.abs().max() <= bound),
            "reset_parameters() draws new rows": not torch.equal(before, weight.detach()),
        },
    }


@demo("EmbeddingCollection: one vector per id, no pooling")
def embedding_collection(dim: int = 3, seed: int = 0) -> dict[str, Any]:
    """Sequence features keep every id's vector, as a JaggedTensor per feature.

    Pooling throws order away; a sequence model (attention over a user's
    history, for example) needs the vectors one by one, and that is what an
    EmbeddingCollection returns.
    """
    torch.manual_seed(seed)
    tables = [
        configs.EmbeddingConfig(
            name="item_table",
            embedding_dim=dim,
            num_embeddings=10,
            feature_names=["item", "history"],
        )
    ]
    ec = modules.EmbeddingCollection(tables=tables, need_indices=True)
    kjt = _batch()
    out = ec(kjt.split([1, 2])[1])  # only the item features; EC tables must cover every key
    weight = ec.embeddings["item_table"].weight
    history = out["history"]
    return {
        "history values": history.values().detach(),
        "facts": {
            "output type": f"dict[str, {type(history).__name__}]",
            "history: values() shape (ids, dim)": tuple(history.values().shape),
            "history: lengths()": history.lengths().tolist(),
            "values == weight[ids]": bool(
                torch.equal(history.values(), weight[kjt["history"].values()])
            ),
            # With need_indices=True the JaggedTensor also carries the input ids.
            "history: weights() (= the ids, need_indices)": history.weights().tolist(),
            "need_indices()": ec.need_indices(),
            "embedding_dim()": ec.embedding_dim(),
            "embedding_names_by_table()": ec.embedding_names_by_table(),
            # Only EmbeddingBagConfig has a pooling field; EmbeddingConfig never pools.
            "EmbeddingConfig has a pooling field": hasattr(ec.embedding_configs()[0], "pooling"),
        },
    }


# ---------------------------------------------------------------------------
# Weighted features and feature processors
# ---------------------------------------------------------------------------


@demo("Weighted features and learnable position weights")
def weighted_features(decay: float = 0.5, seed: int = 0) -> dict[str, Any]:
    """Pool `sum_i w_i * E[id_i]` instead of `sum_i E[id_i]`.

    Weights can come with the data (a rating, a dwell time) or from a feature
    processor. `PositionWeightedModuleCollection` learns one weight per
    position in the bag, so recent history items can count more than old ones.
    Here the position weights start at decay**position to make the effect visible.
    """
    torch.manual_seed(seed)
    table = configs.EmbeddingBagConfig(
        name="item_table", embedding_dim=3, num_embeddings=10, feature_names=["history"]
    )
    ebc = modules.EmbeddingBagCollection(tables=[table], is_weighted=True)
    weight = ebc.embedding_bags["item_table"].weight
    ids, lengths = torch.tensor([4, 9, 8, 7, 2]), torch.tensor([3, 0, 2])

    # 1. Weights that come with the data.
    given = torch.tensor([1.0, 0.5, 0.25, 2.0, 1.0])
    kjt = jagged.KeyedJaggedTensor.from_lengths_sync(
        keys=["history"], values=ids, lengths=lengths, weights=given
    )
    by_data = ebc(kjt)["history"]
    manual = F.embedding_bag(
        ids, weight, torch.tensor([0, 3, 3]), mode="sum", per_sample_weights=given
    )

    # 2. Weights learned per position by a feature processor.
    positions = fp.PositionWeightedModuleCollection({"history": 4})
    with torch.no_grad():
        positions.position_weights["history"].copy_(decay ** torch.arange(4.0))
    model = fp_modules.FeatureProcessedEmbeddingBagCollection(ebc, positions)
    unweighted = jagged.KeyedJaggedTensor.from_lengths_sync(
        keys=["history"], values=ids, lengths=lengths
    )
    processed = positions(unweighted)
    pooled = model(unweighted)["history"]
    pooled.sum().backward()
    return {
        "position weights": positions.position_weights["history"].detach(),
        "facts": {
            "EBC(is_weighted=True) == F.embedding_bag(per_sample_weights)": bool(
                torch.allclose(by_data, manual, atol=1e-6)
            ),
            "weights the processor attached": [round(w, 4) for w in processed.weights().tolist()],
            "sample 0 == E[4] + d*E[9] + d^2*E[8]": bool(
                torch.allclose(
                    pooled[0], weight[4] + decay * weight[9] + decay**2 * weight[8], atol=1e-6
                )
            ),
            "empty bag pools to zeros": pooled[1].abs().sum().item() == 0.0,
            "position weights get gradients": positions.position_weights["history"].grad
            is not None,
            "gradient per position": [
                round(g, 4) for g in positions.position_weights["history"].grad.tolist()
            ],
        },
    }


# ---------------------------------------------------------------------------
# Managed collisions
# ---------------------------------------------------------------------------


def _zipf_ids(batches: int, size: int, vocabulary: int, generator: torch.Generator) -> list:
    """Ids from a large space whose popularity follows a power law, like real traffic."""
    ranks = torch.arange(1, vocabulary + 1, dtype=torch.float64)
    probs = 1.0 / ranks**1.1
    # A fixed scramble so popular ids are not simply the small numbers.
    ids = (torch.arange(vocabulary) * 7919 + 104_729) % 1_000_003
    draws = torch.multinomial(probs, batches * size, replacement=True, generator=generator)
    return list(ids[draws].view(batches, size))


@demo("Managed collisions: a fixed table for an unbounded id space")
def managed_collisions(
    policy: str = "LFU",
    slots: int = 8,
    batches: int = 20,
    batch_size: int = 16,
    seed: int = 0,
) -> dict[str, Any]:
    """Map raw ids from a space of a million onto a table of `slots` rows.

    Hashing (id % rows) makes unrelated ids share a row forever. A managed
    collision module instead keeps the ids it has seen most often (LFU), most
    recently (LRU) or a mix (DistanceLFU) in the table and evicts the rest; an
    id that is not in the table is sent to the last row, a shared fallback.
    After each eviction the module reports which rows changed owner so their
    embeddings can be reset.
    """
    g = torch.Generator().manual_seed(seed)
    policies = {
        "LFU": mc.LFU_EvictionPolicy,
        "LRU": mc.LRU_EvictionPolicy,
        "DistanceLFU": mc.DistanceLFU_EvictionPolicy,
    }
    module = mc.MCHManagedCollisionModule(
        zch_size=slots,
        device=torch.device("cpu"),
        eviction_policy=policies[policy](),
        # Evict and admit new ids after every batch, so the table moves quickly.
        eviction_interval=1,
        input_hash_size=1_000_003,
    )
    config = configs.EmbeddingBagConfig(
        name="item_table", embedding_dim=2, num_embeddings=slots, feature_names=["item"]
    )
    collection = mc.ManagedCollisionCollection({"item_table": module}, [config])
    model = mc_modules.ManagedCollisionEmbeddingBagCollection(
        modules.EmbeddingBagCollection(tables=[config]),
        collection,
        return_remapped_features=True,
    )
    model.train()
    stream = _zipf_ids(batches, batch_size, 400, g)
    table: list[list[int]] = []
    hits, last = [], None
    empty = torch.iinfo(torch.int64).max
    for ids in stream:
        # Count a hit when the id already owned a row BEFORE this batch. In
        # training mode the module first admits the batch's own ids and then
        # remaps, so counting after the call would flatter every policy.
        owned = set(table[-1]) if table else set()
        hits.append(sum(int(i) in owned for i in ids.tolist()) / len(ids))
        kjt = jagged.KeyedJaggedTensor.from_lengths_sync(
            keys=["item"], values=ids, lengths=torch.ones(batch_size, dtype=torch.int32)
        )
        _, remapped = model(kjt)
        # Two buffers hold the state: raw ids (sorted, for a binary search) and
        # the row each of them owns.
        raw = module._mch_sorted_raw_ids.tolist()
        owner = module._mch_remapped_ids_mapping.tolist()
        by_row = {row: raw_id for raw_id, row in zip(raw, owner, strict=True)}
        table.append([-1 if by_row.get(r, empty) == empty else by_row[r] for r in range(slots)])
        last = (ids, remapped["item"].values())
    # The same wrapper exists for unpooled lookups: one vector per id.
    seq_config = configs.EmbeddingConfig(
        name="item_table", embedding_dim=2, num_embeddings=slots, feature_names=["item"]
    )
    seq_model = mc_modules.ManagedCollisionEmbeddingCollection(
        modules.EmbeddingCollection(tables=[seq_config]),
        mc.ManagedCollisionCollection(
            {
                "item_table": mc.MCHManagedCollisionModule(
                    zch_size=slots,
                    device=torch.device("cpu"),
                    eviction_policy=policies[policy](),
                    eviction_interval=1,
                    input_hash_size=1_000_003,
                )
            },
            [seq_config],
        ),
    )
    seq_out, _ = seq_model(kjt)
    # The best any fixed table can do: give rows to the most frequent ids.
    counts = torch.cat(stream).unique(return_counts=True)[1].sort(descending=True).values
    best = float(counts[: slots - 1].sum() / counts.sum())
    return {
        "table": table,
        "hit rate": hits,
        "best fixed table": best,
        "last batch": {"raw ids": last[0].tolist(), "rows": last[1].tolist()},
        "facts": {
            "output_size() (rows)": module.output_size(),
            "input_size() (raw id space)": module.input_size(),
            "distinct raw ids seen": len(counts),
            "mean hit rate after the first batch": round(sum(hits[1:]) / max(len(hits) - 1, 1), 3),
            "share of ids the top rows-1 ids cover": round(best, 3),
            "fallback row (ids without a row)": slots - 1,
            "ManagedCollisionEmbeddingCollection output (ids, dim)": tuple(
                seq_out["item"].values().shape
            ),
        },
    }


# ---------------------------------------------------------------------------
# Interaction modules
# ---------------------------------------------------------------------------


def _param_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


@demo("Interaction modules: MLP, CrossNet variants, FM and DeepFM")
def interaction_modules(
    in_features: int = 16, num_layers: int = 2, low_rank: int = 4, seed: int = 0
) -> dict[str, Any]:
    """The building blocks that combine embeddings, each checked against its formula.

    CrossNet builds explicit feature crosses x0 * (W x_l + b) + x_l, so after
    L layers it holds polynomials of degree L + 1 in the inputs. The variants
    trade parameters for expressiveness: low rank (W = U V), a vector instead
    of a matrix (DCN-v1), or a mixture of low-rank experts (DCN-v2).
    """
    torch.manual_seed(seed)
    x = torch.randn(5, in_features)
    nets = {
        "CrossNet": crossnet.CrossNet(in_features, num_layers),
        "LowRankCrossNet": crossnet.LowRankCrossNet(in_features, num_layers, low_rank),
        "VectorCrossNet": crossnet.VectorCrossNet(in_features, num_layers),
        "LowRankMixtureCrossNet": crossnet.LowRankMixtureCrossNet(
            in_features, num_layers, num_experts=4, low_rank=low_rank
        ),
    }
    with torch.no_grad():
        # CrossNet by hand: kernels (N x N) and biases (N x 1) per layer.
        cross = nets["CrossNet"]
        xl = x
        for w, b in zip(cross.kernels, cross.bias, strict=True):
            xl = x * (xl @ w.T + b.T) + xl
        cross_ok = torch.allclose(cross(x), xl, atol=1e-5)

        # FactorizationMachine flattens ALL embeddings into one vector v and
        # returns 0.5 * ((sum v)^2 - sum v^2) = sum over pairs a<b of v_a * v_b:
        # every scalar times every other, also within one embedding. The
        # textbook FM sums dot products <e_i, e_j> of different features only.
        embs = [torch.randn(5, 2, 4), torch.randn(5, 1, 4)]
        flat = torch.cat([e.flatten(1) for e in embs], dim=1)
        fm = deepfm.FactorizationMachine()(embs)
        pairs = sum(flat[:, a] * flat[:, b] for a, b in itertools.combinations(range(12), 2))
        stacked = torch.cat(embs, dim=1)
        textbook = sum(
            (stacked[:, i] * stacked[:, j]).sum(-1) for i, j in itertools.combinations(range(3), 2)
        )
        deep = deepfm.DeepFM(dense_module=nn.Linear(12, 3))
        deep_ok = torch.allclose(deep(embs), deep.dense_module(flat), atol=1e-6)

        relu_mlp = mlp.MLP(in_features, [8, 4])
        swish_mlp = mlp.MLP(in_features, [8, 4], activation="swish_layernorm")
        sln = activation.SwishLayerNorm(in_features)
        swish_ok = torch.allclose(
            sln(x), x * torch.sigmoid(F.layer_norm(x, (in_features,))), atol=1e-6
        )
        first = relu_mlp._mlp[0]
    return {
        "parameters": {name: _param_count(net) for name, net in nets.items()},
        "facts": {
            "output shapes": {name: tuple(net(x).shape) for name, net in nets.items()},
            "CrossNet == x0 * (W x_l + b) + x_l, by hand": bool(cross_ok),
            "FM == sum of all pairwise products of the flattened input": bool(
                torch.allclose(fm.squeeze(1), pairs, atol=1e-4)
            ),
            "FM == textbook sum of <e_i, e_j> over features": bool(
                torch.allclose(fm.squeeze(1), textbook, atol=1e-4)
            ),
            "DeepFM == dense_module(flattened embeddings)": bool(deep_ok),
            "SwishLayerNorm == x * sigmoid(LayerNorm(x))": bool(swish_ok),
            "MLP layers are Perceptrons": isinstance(first, mlp.Perceptron),
            "MLP(relu) parameters": _param_count(relu_mlp),
            "MLP(swish_layernorm) parameters (adds LayerNorm)": _param_count(swish_mlp),
        },
    }
