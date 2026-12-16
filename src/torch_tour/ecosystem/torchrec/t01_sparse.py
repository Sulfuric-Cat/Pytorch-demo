"""torchrec/01 · Sparse data structures.

A recommendation model reads features such as "the last items this user
clicked": every sample has a different number of ids, many have none, and a
batch carries dozens of such features at once. torchrec stores them as one flat
buffer of ids plus a lengths vector (`JaggedTensor`), groups many features under
keys (`KeyedJaggedTensor`, the input of every embedding module), and returns
pooled results as one dense block addressed by key (`KeyedTensor`). This topic
draws each layout and shows why it beats padding.

Docs: https://meta-pytorch.org/torchrec/datatypes-api-reference.html
      https://docs.pytorch.org/tutorials/intermediate/torchrec_intro_tutorial.html
"""

from __future__ import annotations

import contextlib
import logging
import warnings
from collections.abc import Iterator, Sequence
from typing import Any

import torch

from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo


class _DropAll(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return False


@contextlib.contextmanager
def quiet_torchrec_logs(*loggers: str) -> Iterator[None]:
    """Silence the two harmless warnings torchrec prints on first use, then undo.

    Importing fbgemm-gpu logs a "compat table has no entry" warning on the
    *root* logger with `logging.warning`, which would also call
    `logging.basicConfig()` and so install a handler on the root logger for
    the whole process. A temporary NullHandler prevents that, a temporary
    filter drops the message, and both are removed afterwards so that logging
    for other code is left exactly as it was. The first JaggedTensor ever built
    also logs a one-off torch.fx note; it is filtered the same way. Some
    torchrec.metrics modules import torchmetrics, whose import raises a
    DeprecationWarning about distutils; `catch_warnings` restores the filters.
    Names in `loggers` are silenced too, for the duration of the block only.
    """
    root = logging.getLogger()
    named = [logging.getLogger(name) for name in ("torch.fx._symbolic_trace", *loggers)]
    drop, guard = _DropAll(), logging.NullHandler()
    root.addHandler(guard)
    root.addFilter(drop)
    for log in named:
        log.addFilter(drop)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            yield
    finally:
        for log in named:
            log.removeFilter(drop)
        root.removeFilter(drop)
        root.removeHandler(guard)


def import_torchrec(name: str = "torchrec") -> Any:
    """`optional_import` of a torchrec module with its import-time warnings silenced."""
    with quiet_torchrec_logs():
        module = optional_import(name)
        if module and name == "torchrec.sparse.jagged_tensor":
            # Spend the once-per-process torch.fx note while the filter is on.
            module.JaggedTensor(values=torch.zeros(0), lengths=torch.zeros(0, dtype=torch.int32))
    return module


jagged = import_torchrec("torchrec.sparse.jagged_tensor")
regroup = import_torchrec("torchrec.modules.regroup")

_JT = "torchrec.sparse.jagged_tensor"

TOPIC = Topic(
    id="torchrec/01",
    title="Sparse data structures",
    summary=(
        "JaggedTensor (values, lengths, offsets and their dense views), KeyedJaggedTensor "
        "(many features in one buffer, per key and per sample), reshaping a KJT (permute, "
        "split, concat, variable batch per feature) and KeyedTensor for pooled outputs, "
        "with the memory a padded layout would waste."
    ),
    requires=("lib:torchrec",),
    apis=(
        Api(f"{_JT}.JaggedTensor"),
        Api(f"{_JT}.JaggedTensor.values"),
        Api(f"{_JT}.JaggedTensor.lengths"),
        Api(f"{_JT}.JaggedTensor.offsets"),
        Api(f"{_JT}.JaggedTensor.weights"),
        Api(f"{_JT}.JaggedTensor.lengths_or_none"),
        Api(f"{_JT}.JaggedTensor.offsets_or_none"),
        Api(f"{_JT}.JaggedTensor.weights_or_none"),
        Api(f"{_JT}.JaggedTensor.to_dense"),
        Api(f"{_JT}.JaggedTensor.to_dense_weights"),
        Api(f"{_JT}.JaggedTensor.to_padded_dense"),
        Api(f"{_JT}.JaggedTensor.to_padded_dense_weights"),
        Api(f"{_JT}.JaggedTensor.from_dense"),
        Api(f"{_JT}.JaggedTensor.from_dense_lengths"),
        Api(f"{_JT}.JaggedTensor.empty"),
        Api(f"{_JT}.JaggedTensor.size_in_bytes"),
        Api(f"{_JT}.JaggedTensor.to"),
        Api(f"{_JT}.KeyedJaggedTensor"),
        Api(f"{_JT}.KeyedJaggedTensor.from_lengths_sync"),
        Api(f"{_JT}.KeyedJaggedTensor.from_offsets_sync"),
        Api(f"{_JT}.KeyedJaggedTensor.from_jt_dict"),
        Api(f"{_JT}.KeyedJaggedTensor.keys"),
        Api(f"{_JT}.KeyedJaggedTensor.values"),
        Api(f"{_JT}.KeyedJaggedTensor.lengths"),
        Api(f"{_JT}.KeyedJaggedTensor.offsets"),
        Api(f"{_JT}.KeyedJaggedTensor.weights"),
        Api(f"{_JT}.KeyedJaggedTensor.weights_or_none"),
        Api(f"{_JT}.KeyedJaggedTensor.stride"),
        Api(f"{_JT}.KeyedJaggedTensor.stride_per_key"),
        Api(f"{_JT}.KeyedJaggedTensor.length_per_key"),
        Api(f"{_JT}.KeyedJaggedTensor.length_per_key_or_none"),
        Api(f"{_JT}.KeyedJaggedTensor.offset_per_key"),
        Api(f"{_JT}.KeyedJaggedTensor.offset_per_key_or_none"),
        Api(f"{_JT}.KeyedJaggedTensor.index_per_key"),
        Api(f"{_JT}.KeyedJaggedTensor.to_dict"),
        Api(f"{_JT}.KeyedJaggedTensor.permute"),
        Api(f"{_JT}.KeyedJaggedTensor.split"),
        Api(f"{_JT}.KeyedJaggedTensor.concat"),
        Api(f"{_JT}.KeyedJaggedTensor.empty"),
        Api(f"{_JT}.KeyedJaggedTensor.empty_like"),
        Api(f"{_JT}.KeyedJaggedTensor.sync"),
        Api(f"{_JT}.KeyedJaggedTensor.unsync"),
        Api(f"{_JT}.KeyedJaggedTensor.size_in_bytes"),
        Api(f"{_JT}.KeyedJaggedTensor.variable_stride_per_key"),
        Api(f"{_JT}.KeyedJaggedTensor.stride_per_key_per_rank"),
        Api(f"{_JT}.KeyedJaggedTensor.inverse_indices"),
        Api(f"{_JT}.KeyedJaggedTensor.inverse_indices_or_none"),
        Api(f"{_JT}.KeyedTensor"),
        Api(f"{_JT}.KeyedTensor.from_tensor_list"),
        Api(f"{_JT}.KeyedTensor.keys"),
        Api(f"{_JT}.KeyedTensor.values"),
        Api(f"{_JT}.KeyedTensor.key_dim"),
        Api(f"{_JT}.KeyedTensor.length_per_key"),
        Api(f"{_JT}.KeyedTensor.offset_per_key"),
        Api(f"{_JT}.KeyedTensor.to_dict"),
        Api(f"{_JT}.KeyedTensor.regroup"),
        Api(f"{_JT}.KeyedTensor.regroup_as_dict"),
        Api(
            "torchrec.modules.regroup.KTRegroupAsDict",
            url="https://github.com/meta-pytorch/torchrec/blob/v1.10.0/torchrec/modules/regroup.py",
        ),
    ),
    docs=(
        "https://meta-pytorch.org/torchrec/datatypes-api-reference.html",
        "https://docs.pytorch.org/tutorials/intermediate/torchrec_intro_tutorial.html",
        "https://meta-pytorch.org/torchrec/concepts.html",
    ),
)


def _parse_lengths(lengths: Sequence[int] | str) -> list[int]:
    """Accept (2, 0, 3) or "2,0,3", so a notebook text box can drive a demo."""
    if isinstance(lengths, str):
        return [int(part) for part in lengths.replace(" ", "").split(",") if part != ""]
    return [int(n) for n in lengths]


# ---------------------------------------------------------------------------
# JaggedTensor
# ---------------------------------------------------------------------------


@demo("JaggedTensor: one flat buffer plus lengths")
def jagged_tensor(lengths: Sequence[int] | str = (2, 0, 3, 1), pad_to: int = 4) -> dict[str, Any]:
    """One feature for a batch of samples, each with its own number of ids.

    The ids of all samples sit back to back in `values`; `lengths[i]` says how
    many belong to sample i, and `offsets` (the running sum, one longer than
    lengths) says where each sample starts. Nothing is padded, so a sample with
    no ids costs nothing.
    """
    sizes = _parse_lengths(lengths)
    total = sum(sizes)
    # Ids 10, 11, 12, ... make it easy to see which slot ends up where.
    values = torch.arange(10, 10 + total)
    weights = torch.linspace(0.1, 1.0, total) if total else torch.zeros(0)
    jt = jagged.JaggedTensor(
        values=values, lengths=torch.tensor(sizes, dtype=torch.int32), weights=weights
    )
    offsets = jt.offsets()
    padded = jt.to_padded_dense(desired_length=pad_to, padding_value=-1)

    # Round trips from the two dense forms a data pipeline usually has.
    from_list = jagged.JaggedTensor.from_dense(jt.to_dense())
    dense_rows = jt.to_padded_dense(desired_length=max([*sizes, 1]), padding_value=0)
    from_padded = jagged.JaggedTensor.from_dense_lengths(dense_rows, jt.lengths())

    # A JaggedTensor built from lengths only computes offsets when asked:
    # the "_or_none" accessors show what is cached right now.
    lazy = jagged.JaggedTensor(values=values, lengths=torch.tensor(sizes))
    cached_before = lazy.offsets_or_none() is not None
    lazy.offsets()
    return {
        "values": values,
        "lengths": sizes,
        "offsets": offsets.tolist(),
        "weights": weights,
        "padded": padded,
        "facts": {
            "values[offsets[i]:offsets[i+1]] == to_dense()[i]": all(
                torch.equal(values[int(offsets[i]) : int(offsets[i + 1])], row)
                for i, row in enumerate(jt.to_dense())
            ),
            "to_dense() returns": f"a list of {len(jt.to_dense())} tensors",
            f"to_padded_dense(desired_length={pad_to}) shape": tuple(padded.shape),
            # Longer rows are cut, not reported: desired_length truncates.
            "ids lost by truncation": max(0, total - int((padded >= 0).sum())),
            "to_padded_dense_weights() shape": tuple(
                jt.to_padded_dense_weights(desired_length=pad_to).shape
            ),
            "to_dense_weights()[last]": jt.to_dense_weights()[-1].tolist(),
            "from_dense(to_dense()) round trip": torch.equal(from_list.values(), values),
            "from_dense_lengths(padded, lengths) round trip": torch.equal(
                from_padded.values(), values
            ),
            "weights_or_none() of an unweighted JT": lazy.weights_or_none(),
            "offsets cached before .offsets()": cached_before,
            "offsets cached after .offsets()": lazy.offsets_or_none() is not None,
            "lengths_or_none() given lengths": lazy.lengths_or_none() is not None,
            "JaggedTensor.empty() values": tuple(jagged.JaggedTensor.empty().values().shape),
            "size_in_bytes()": jt.size_in_bytes(),
            # .to() moves values, lengths, offsets and weights together.
            "device after .to('cpu')": str(jt.to("cpu").values().device),
        },
    }


# ---------------------------------------------------------------------------
# KeyedJaggedTensor
# ---------------------------------------------------------------------------


def example_kjt(weighted: bool = False) -> Any:
    """Two features for a batch of 3 samples, used by several demos.

    Lengths are listed key by key: first the 3 lengths of "user", then the
    3 lengths of "item". That key-major order is the whole trick of the layout.
    """
    values = torch.tensor([10, 11, 12, 20, 21, 22, 23])
    lengths = torch.tensor([2, 0, 1, 1, 3, 0])
    return jagged.KeyedJaggedTensor.from_lengths_sync(
        keys=["user", "item"],
        values=values,
        lengths=lengths,
        weights=torch.linspace(0.5, 2.0, len(values)) if weighted else None,
    )


@demo("KeyedJaggedTensor: many features, one buffer")
def keyed_jagged_tensor(
    keys: Sequence[str] = ("user", "item", "history"),
    batch_size: int = 3,
    max_ids: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """Several sparse features of one batch, stored key by key.

    `lengths` has `len(keys) * batch_size` entries: all samples of the first
    key, then all samples of the second, and so on. `stride()` is the batch
    size, `length_per_key()` how many ids each key holds in total, and
    `offset_per_key()` where each key's ids start in `values`.
    """
    g = torch.Generator().manual_seed(seed)
    keys = list(keys)
    lengths = torch.randint(0, max_ids + 1, (len(keys) * batch_size,), generator=g)
    # Ids are tagged by key (100s for the first key, 200s for the second, ...)
    # so the figure shows which key each slot belongs to.
    per_key = lengths.view(len(keys), batch_size).sum(dim=1).tolist()
    values = torch.cat(
        [100 * (k + 1) + torch.arange(n) for k, n in enumerate(per_key)]
        or [torch.zeros(0, dtype=torch.long)]
    )
    kjt = jagged.KeyedJaggedTensor.from_lengths_sync(keys=keys, values=values, lengths=lengths)
    same = jagged.KeyedJaggedTensor.from_offsets_sync(
        keys=keys, values=values, offsets=kjt.offsets()
    )
    per_key_view = {
        # kjt[key] (KeyedJaggedTensor.__getitem__) slices out one feature as a
        # JaggedTensor that shares the values buffer.
        key: {"values": kjt[key].values().tolist(), "lengths": kjt[key].lengths().tolist()}
        for key in keys
    }
    as_dict = kjt.to_dict()
    per_sample = [
        {key: as_dict[key].to_dense()[i].tolist() for key in keys} for i in range(batch_size)
    ]
    return {
        "keys": kjt.keys(),
        "values": kjt.values(),
        "lengths": kjt.lengths().tolist(),
        "offsets": kjt.offsets().tolist(),
        "per_key": per_key_view,
        "per_sample": per_sample,
        "facts": {
            "stride() (batch size)": kjt.stride(),
            "stride_per_key()": kjt.stride_per_key(),
            "length_per_key()": kjt.length_per_key(),
            "offset_per_key()": kjt.offset_per_key(),
            "index_per_key()": kjt.index_per_key(),
            "len(lengths) == len(keys) * stride": len(kjt.lengths()) == len(keys) * kjt.stride(),
            "from_offsets_sync gives the same lengths": torch.equal(same.lengths(), kjt.lengths()),
            "to_dict() value type": type(as_dict[keys[0]]).__name__,
            "kjt[key].values() is a view of kjt.values()": (
                as_dict[keys[-1]].values().untyped_storage().data_ptr()
                == kjt.values().untyped_storage().data_ptr()
            ),
            "size_in_bytes()": kjt.size_in_bytes(),
        },
    }


@demo("Sync, permute, split, concat and a variable batch per key")
def kjt_operations(order: str = "item,user") -> dict[str, Any]:
    """The operations a sharded model performs on its input before any lookup.

    Model parallelism sends each feature to the rank that owns its table, so
    the KJT is reordered (`permute`), cut into groups of keys (`split`) and put
    back together (`concat`). The "_sync" constructors compute the per-key
    totals at once; on a GPU that costs a device-to-host copy, which is why
    the plain constructor and `unsync()` leave them for later.
    """
    kjt = example_kjt(weighted=True)
    names = kjt.keys()
    wanted = [key.strip() for key in order.split(",") if key.strip() in names] or names
    permuted = kjt.permute([names.index(key) for key in wanted])
    first, second = kjt.split([1, 1])
    extra = jagged.KeyedJaggedTensor.from_jt_dict(
        {
            "page": jagged.JaggedTensor(
                values=torch.tensor([30, 31, 32]), lengths=torch.tensor([1, 2, 0])
            )
        }
    )
    # concat needs the same batch size and either all or none weighted.
    joined = jagged.KeyedJaggedTensor.concat([example_kjt(), extra])
    try:
        jagged.KeyedJaggedTensor.concat([kjt, extra])
        mixed = "no error"
    except ValueError as err:
        mixed = f"ValueError: {err}"

    lazy = jagged.KeyedJaggedTensor(keys=names, values=kjt.values(), lengths=kjt.lengths())
    before = lazy.length_per_key_or_none()
    lazy.sync()
    unsynced = example_kjt().unsync()

    # Variable batch per key (VBE): two samples share the same user, so the
    # user feature is sent once per *distinct* user. inverse_indices maps every
    # sample back to its row; the embedding modules expand the result.
    vbe = jagged.KeyedJaggedTensor(
        keys=["user", "item"],
        values=torch.tensor([7, 8, 1, 2, 3]),
        lengths=torch.tensor([1, 1, 1, 1, 1]),
        stride_per_key_per_rank=[[2], [3]],
        inverse_indices=(["user", "item"], torch.tensor([[0, 0, 1], [0, 1, 2]])),
    )
    return {
        "permuted": {"keys": permuted.keys(), "values": permuted.values().tolist()},
        "split": [
            {"keys": part.keys(), "values": part.values().tolist()} for part in (first, second)
        ],
        "concat": {"keys": joined.keys(), "lengths": joined.lengths().tolist()},
        "facts": {
            "weights follow the permutation": torch.equal(
                permuted["user"].weights(), kjt["user"].weights()
            ),
            "weights_or_none() of a weighted KJT": kjt.weights_or_none() is not None,
            "concat(weighted, unweighted)": mixed,
            "weights() of 'item'": [round(w, 2) for w in kjt["item"].weights().tolist()],
            "plain constructor: length_per_key_or_none()": before,
            "after sync(): length_per_key_or_none()": lazy.length_per_key_or_none(),
            "after unsync(): offset_per_key_or_none()": unsynced.offset_per_key_or_none(),
            "empty().keys()": jagged.KeyedJaggedTensor.empty().keys(),
            "empty_like(kjt).keys()": jagged.KeyedJaggedTensor.empty_like(kjt).keys(),
            "inverse_indices_or_none() of a normal KJT": kjt.inverse_indices_or_none(),
            "VBE: variable_stride_per_key()": vbe.variable_stride_per_key(),
            "VBE: stride_per_key()": vbe.stride_per_key(),
            "VBE: stride_per_key_per_rank()": vbe.stride_per_key_per_rank(),
            "VBE: stride() (the full batch)": vbe.stride(),
            "VBE: inverse_indices()[1]": vbe.inverse_indices()[1].tolist(),
        },
    }


# ---------------------------------------------------------------------------
# KeyedTensor
# ---------------------------------------------------------------------------


@demo("KeyedTensor: pooled embeddings addressed by key")
def keyed_tensor(batch_size: int = 2, dims: Sequence[int] = (2, 3, 1)) -> dict[str, Any]:
    """What an EmbeddingBagCollection returns: one (batch, sum of dims) tensor.

    Keeping every pooled feature in one contiguous block lets the next layer
    concatenate for free; `to_dict()` gives views per key, and `regroup` builds
    the groups a model's towers want (for example user features vs item
    features) in a single fused copy instead of many slices and cats.
    """
    dims = [int(d) for d in dims]
    keys = [f"f{i}" for i in range(len(dims))]
    # Column j of key k holds 10*k + j, so a value tells where it came from.
    blocks = [
        (10 * k + torch.arange(d, dtype=torch.float32)).expand(batch_size, d).clone()
        for k, d in enumerate(dims)
    ]
    kt = jagged.KeyedTensor.from_tensor_list(keys, blocks)
    extra = jagged.KeyedTensor(keys=["g0"], length_per_key=[2], values=-torch.ones(batch_size, 2))
    groups = [[keys[0], "g0"], keys[1:]]
    grouped = jagged.KeyedTensor.regroup([kt, extra], groups)
    named = jagged.KeyedTensor.regroup_as_dict([kt, extra], groups, ["tower_a", "tower_b"])
    # The same regrouping as a module: it caches the index plan on first call.
    module = regroup.KTRegroupAsDict(groups=groups, keys=["tower_a", "tower_b"])
    by_module = module([kt, extra])
    return {
        "values": kt.values(),
        "keys": kt.keys(),
        "length_per_key": kt.length_per_key(),
        "groups": groups,
        "grouped": grouped,
        "facts": {
            "values() shape": tuple(kt.values().shape),
            "key_dim()": kt.key_dim(),
            "offset_per_key()": kt.offset_per_key(),
            "to_dict() shapes": {k: tuple(v.shape) for k, v in kt.to_dict().items()},
            "regroup shapes": [tuple(t.shape) for t in grouped],
            "regroup_as_dict keys": list(named),
            "KTRegroupAsDict == regroup_as_dict": all(
                torch.equal(by_module[k], named[k]) for k in named
            ),
        },
    }


# ---------------------------------------------------------------------------
# Why not pad?
# ---------------------------------------------------------------------------


@demo("Why jagged: memory of padded vs jagged batches")
def padding_cost(
    batch_size: int = 512, max_length: int = 200, alpha: float = 1.5, seed: int = 0
) -> dict[str, Any]:
    """Bytes needed for one feature whose lengths follow a power law.

    Interaction histories are heavy-tailed: most users have a handful of
    events, a few have hundreds. Padding every row to the longest one stores
    mostly padding; the jagged layout stores only the ids plus one length
    per sample. `alpha` is the power-law exponent (larger = fewer long rows).
    """
    g = torch.Generator().manual_seed(seed)
    # Inverse-CDF sampling of a discrete power law on 1..max_length (0 = empty row).
    u = torch.rand(batch_size, generator=g)
    lengths = (u ** (-1.0 / alpha)).floor().long().clamp(max=max_length) - 1
    lengths = lengths.clamp(min=0)
    values = torch.zeros(int(lengths.sum()), dtype=torch.long)
    jt = jagged.JaggedTensor(values=values, lengths=lengths)
    longest = int(lengths.max())
    padded = jt.to_padded_dense()
    jagged_bytes = values.numel() * values.element_size() + lengths.numel() * 8
    padded_bytes = padded.numel() * padded.element_size()
    return {
        "lengths": lengths,
        "facts": {
            "samples": batch_size,
            "ids in total": int(lengths.sum()),
            "longest row": longest,
            "median row": int(lengths.median()),
            "empty rows": int((lengths == 0).sum()),
            "padded shape": tuple(padded.shape),
            "padded bytes": padded_bytes,
            "jagged bytes (values + lengths)": jagged_bytes,
            "JaggedTensor.size_in_bytes()": jt.size_in_bytes(),
            "padded / jagged": round(padded_bytes / max(jagged_bytes, 1), 1),
        },
    }
