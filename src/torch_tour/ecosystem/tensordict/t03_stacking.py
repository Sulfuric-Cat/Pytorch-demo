"""tensordict/03 · Stacking, lazy stacks and variable-size data.

Batching means stacking samples, and real samples rarely have the same size:
sentences have different lengths, episodes end at different steps, point
clouds have different numbers of points. tensordict offers three answers: a
dense stack when the shapes agree, a lazy stack that keeps each sample as it
is and stacks on demand, and padding (with masks) when a model needs one
rectangular tensor. Packing goes the other way and flattens every leaf into
one feature matrix.

Docs: https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.LazyStackedTensorDict.html
      https://docs.pytorch.org/tensordict/stable/reference/tensordict.html
      https://docs.pytorch.org/tensordict/stable/tutorials/tensordict_manipulation.html
"""

from __future__ import annotations

from typing import Any

import torch

from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

tensordict = optional_import("tensordict")

_LAZY = "tensordict.LazyStackedTensorDict"

TOPIC = Topic(
    id="tensordict/03",
    title="Stacking, lazy stacks and variable-size data",
    summary=(
        "Dense stack and cat, lazy stacks of samples with different shapes or keys and the "
        "ways to read them (lists, padded tensors, nested tensors), turning lazy stacks back "
        "into dense ones, padding with masks and unpadding, the memory cost of padding, and "
        "packing every leaf into one feature tensor with PackLayout."
    ),
    requires=("lib:tensordict",),
    apis=(
        Api("tensordict.stack"),
        Api("tensordict.cat"),
        Api("tensordict.lazy_stack"),
        Api(_LAZY),
        Api(f"{_LAZY}.lazy_stack"),
        Api(f"{_LAZY}.get"),
        Api(f"{_LAZY}.densify"),
        Api(f"{_LAZY}.to_padded_tensor"),
        Api(f"{_LAZY}.append"),
        Api(f"{_LAZY}.insert"),
        Api(f"{_LAZY}.contiguous"),
        Api(f"{_LAZY}.to_tensordict"),
        Api("tensordict.TensorDict.to_lazystack"),
        Api("tensordict.dense_stack_tds"),
        Api("tensordict.maybe_dense_stack"),
        Api("tensordict.pad"),
        Api("tensordict.pad_sequence"),
        Api("tensordict.unpad_sequence"),
        Api("tensordict.TensorDict.pack"),
        Api("tensordict.PackLayout"),
        Api("tensordict.PackLayout.unpack"),
        Api("torch.nested.nested_tensor"),
    ),
    docs=(
        "https://docs.pytorch.org/tensordict/stable/tutorials/tensordict_manipulation.html",
        "https://docs.pytorch.org/docs/2.15/nested.html",
    ),
)


def _samples(lengths: list[int], features: int = 4, seed: int = 0) -> list[Any]:
    """One TensorDict per sequence: tokens (n,), embeddings (n, features), a scalar label.

    The samples have no batch dimension of their own: the sequence length is
    a feature dimension, which is what lets them differ from one another.
    """
    g = torch.Generator().manual_seed(seed)
    return [
        tensordict.TensorDict(
            tokens=torch.randint(1, 10, (n,), generator=g),
            emb=torch.randn(n, features, generator=g),
            label=torch.tensor(i % 2),
        )
        for i, n in enumerate(lengths)
    ]


def _lengths(n: int, max_len: int, seed: int, spread: str = "uniform") -> list[int]:
    """Sequence lengths in 1..max_len, drawn from one of three shapes of distribution."""
    g = torch.Generator().manual_seed(seed)
    if spread == "long tail":
        # Mostly short with a few long ones, as with sentences or episodes.
        raw = torch.empty(n).exponential_(generator=g) * max_len / 8
    elif spread == "nearly equal":
        raw = max_len * (0.9 + 0.1 * torch.rand(n, generator=g))
    else:
        raw = torch.rand(n, generator=g) * max_len
    return raw.ceil().clamp(1, max_len).int().tolist()


def _bytes(t: torch.Tensor) -> int:
    if t.is_nested:
        # A jagged nested tensor stores its values back to back plus one
        # offset per sample.
        return t.values().numel() * t.element_size() + t.offsets().numel() * 8
    return t.numel() * t.element_size()


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------


@demo("Dense stack and cat")
def dense(dim: int = 0) -> dict[str, Any]:
    """stack adds a batch dimension, cat extends an existing one; both copy into new tensors.

    `torch.stack(tds)` and `tensordict.stack(tds)` are the same call. Every
    input must have the same keys and entry shapes; otherwise stack raises,
    and maybe_dense_stack falls back to a lazy stack instead.
    """
    a = tensordict.TensorDict(
        obs=torch.zeros(3, 2), done=torch.zeros(3, dtype=torch.bool), batch_size=[3]
    )
    b = a.clone().apply_(lambda x: x + 1)
    stacked = tensordict.stack([a, b], dim=dim)
    out: dict[str, Any] = {
        f"stack(dim={dim}) batch_size": list(stacked.batch_size),
        f"stack(dim={dim}) obs shape": list(stacked["obs"].shape),
        "torch.stack gives the same": torch.equal(torch.stack([a, b], dim)["obs"], stacked["obs"]),
        "cat batch_size": list(tensordict.cat([a, b]).batch_size),
        # The stacked tensors are new memory: a write to `a` is not seen.
        "stack copies": stacked["obs"].data_ptr() not in (a["obs"].data_ptr(), b["obs"].data_ptr()),
    }
    ragged = _samples([2, 3])
    try:
        tensordict.stack(ragged)
    except RuntimeError as err:
        out["stack of different shapes"] = f"RuntimeError: {err}"
    out["maybe_dense_stack(same shapes)"] = type(tensordict.maybe_dense_stack([a, b])).__name__
    out["maybe_dense_stack(different shapes)"] = type(tensordict.maybe_dense_stack(ragged)).__name__
    return out


@demo("Lazy stacks of samples with different shapes")
def lazy(
    n: int = 4, max_len: int = 8, read_as: str = "as_padded_tensor", seed: int = 0
) -> dict[str, Any]:
    """A LazyStackedTensorDict keeps a list of TensorDicts and looks like one batch.

    Indexing returns the original sample (no copy), writes go to the
    samples, and the ragged dimension shows as -1 in the printed shapes.
    Reading a ragged entry needs a decision about how to make it rectangular:
    a list, a padded tensor, or a nested tensor.
    """
    samples = _samples(_lengths(n, max_len, seed))
    stack = tensordict.lazy_stack(samples)
    out: dict[str, Any] = {
        "repr": repr(stack),
        "type, batch_size, stack_dim": (
            type(stack).__name__,
            list(stack.batch_size),
            stack.stack_dim,
        ),
        "stack[1] is samples[1]": stack[1] is samples[1],
        "stack.tensordicts[0] is samples[0]": stack.tensordicts[0] is samples[0],
        # Entries with matching shapes stack fine, even in a lazy stack.
        'stack["label"]': stack["label"].tolist(),
    }
    try:
        stack["tokens"]
    except RuntimeError as err:
        out['stack["tokens"]'] = "RuntimeError: " + str(err).split(":")[0]
    readers = {
        "as_list": lambda: [t.tolist() for t in stack.get("tokens", as_list=True)],
        "as_padded_tensor": lambda: stack.get("tokens", as_padded_tensor=True, padding_value=0),
        "as_nested_tensor": lambda: stack.get("tokens", as_nested_tensor=True, layout=torch.jagged),
    }
    value = readers[read_as]()
    out[f'get("tokens", {read_as}=True)'] = (
        f"nested tensor, layout={value.layout}, sizes={[len(t) for t in value.unbind()]}"
        if isinstance(value, torch.Tensor) and value.is_nested
        else value
    )
    # In-place writes through the stack land in the sample tensordicts.
    stack[0]["tokens"].zero_()
    out["samples[0] after stack[0]['tokens'].zero_()"] = samples[0]["tokens"].tolist()
    out["lengths"] = [len(s["tokens"]) for s in samples]
    return out


@demo("Different keys, appending, and back to dense")
def heterogeneous() -> dict[str, Any]:
    """A lazy stack can even hold samples with different keys; keys() lists the common ones.

    append and insert grow a lazy stack one sample at a time, as a rollout
    buffer would. dense_stack_tds, densify and to_padded_tensor are the ways
    back to a dense TensorDict.
    """
    a = tensordict.TensorDict(obs=torch.zeros(2))
    b = tensordict.TensorDict(obs=torch.ones(3), extra=torch.ones(1))
    stack = tensordict.lazy_stack([a, b])
    out: dict[str, Any] = {
        "repr": repr(stack),
        "keys() (common to all)": list(stack.keys()),
    }
    stack.append(tensordict.TensorDict(obs=torch.full((4,), 2.0)))
    stack.insert(0, tensordict.TensorDict(obs=torch.full((1,), 3.0)))
    out["after append and insert: batch_size"] = list(stack.batch_size)
    # densify makes every ragged entry a nested tensor; a key that only some
    # samples have is filled with empty entries for the others.
    dense = stack.densify(layout=torch.jagged)
    out["densify(): type, keys"] = (type(dense).__name__, sorted(dense.keys()))
    out["densify()['obs'].is_nested"] = dense["obs"].is_nested
    padded = dense.select("obs").to_padded_tensor(padding=-1.0)
    out["to_padded_tensor(padding=-1)['obs']"] = padded["obs"].tolist()
    equal = tensordict.lazy_stack([tensordict.TensorDict(x=torch.zeros(2)) for _ in range(3)])
    out["dense_stack_tds(equal shapes)"] = type(tensordict.dense_stack_tds(equal)).__name__
    out["contiguous() on equal shapes"] = type(equal.contiguous()).__name__
    out["to_tensordict() on equal shapes"] = type(equal.to_tensordict()).__name__
    # And the other direction: a dense TensorDict unbound into a lazy stack.
    lazy_again = tensordict.TensorDict(x=torch.zeros(3, 2), batch_size=[3]).to_lazystack(0)
    out["TensorDict.to_lazystack(0)"] = type(lazy_again).__name__
    return out


@demo("Padding with masks, and unpadding")
def padding(n: int = 6, max_len: int = 10, seed: int = 0) -> dict[str, Any]:
    """pad_sequence pads every entry to the longest sample and records where the data is.

    The masks are what a model needs to ignore the padding (in attention, in
    a loss). unpad_sequence uses them to recover the original samples.
    `pad` grows the batch dimensions of one TensorDict, for example to a
    fixed size that a compiled model expects.
    """
    lengths = _lengths(n, max_len, seed)
    # pad_sequence pads along pad_dim and cannot pad scalars, so the scalar
    # labels are left out here and kept separately.
    samples = [s.exclude("label") for s in _samples(lengths)]
    padded = tensordict.pad_sequence(samples, pad_dim=0, padding_value=0, return_mask=True)
    restored = tensordict.unpad_sequence(padded)
    one = samples[0].auto_batch_size_()
    grown = tensordict.pad(one, [1, 2], value=-1)
    return {
        "lengths": lengths,
        "padded": repr(padded),
        "tokens (padded)": padded["tokens"],
        "masks/tokens": padded["masks", "tokens"],
        "unpad_sequence round trip": all(
            torch.equal(r["tokens"], s["tokens"])
            for r, s in zip(restored.tensordicts, samples, strict=True)
        ),
        "pad(sample 0, [1, 2], value=-1)['tokens']": grown["tokens"].tolist(),
        "pad batch_size": f"{list(one.batch_size)} -> {list(grown.batch_size)}",
    }


@demo("Memory: padded versus lazy versus nested")
def memory(
    n: int = 64, max_len: int = 200, features: int = 16, spread: str = "uniform", seed: int = 0
) -> dict[str, Any]:
    """Padding costs memory in proportion to the spread of lengths.

    A lazy stack stores exactly the samples. A padded batch stores
    n * max(lengths) positions. A jagged nested tensor stores the samples back
    to back plus offsets, and is still one tensor a model can consume. One
    long sample among short ones is the worst case for padding.
    """
    lengths = _lengths(n, max_len, seed, spread)
    samples = _samples(lengths, features)
    stack = tensordict.lazy_stack(samples)
    lazy_bytes = sum(_bytes(s["tokens"]) + _bytes(s["emb"]) for s in samples)
    padded = sum(_bytes(stack.get(k, as_padded_tensor=True)) for k in ("tokens", "emb"))
    nested = sum(
        _bytes(stack.get(k, as_nested_tensor=True, layout=torch.jagged)) for k in ("tokens", "emb")
    )
    # torch.nested.nested_tensor builds the same jagged layout from a list.
    direct = torch.nested.nested_tensor([s["emb"] for s in samples], layout=torch.jagged)
    return {
        "lengths": lengths,
        "bytes": {"lazy stack": lazy_bytes, "padded": padded, "nested (jagged)": nested},
        "padding overhead": round(padded / lazy_bytes, 2),
        "share of padded positions": round(1 - sum(lengths) / (n * max(lengths)), 3),
        "nested_tensor matches the lazy stack": torch.equal(
            direct.values(), stack.get("emb", as_nested_tensor=True, layout=torch.jagged).values()
        ),
    }


@demo("pack and PackLayout: every leaf in one feature tensor")
def packing(rows: int = 5) -> dict[str, Any]:
    """pack flattens and concatenates all leaves into (*batch, F); the layout undoes it.

    An MLP wants one feature vector per row, but observations arrive as
    several named entries. pack builds that vector in one copy, in a key
    order that depends only on the set of keys, and PackLayout.unpack turns
    model outputs of the same width back into named entries. The layout is
    hashable and compares by value, so torch.compile can treat it as a constant.
    """
    td = tensordict.TensorDict(
        pos=torch.zeros(rows),
        vel=torch.ones(rows, 3),
        sensors={"lidar": torch.full((rows, 2), 2.0)},
        batch_size=[rows],
    )
    # Columns follow the sorted leaf keys, so two tensordicts with the same
    # keys always pack into the same column order, whatever their insertion order.
    flat, layout = td.pack()
    # unpack only needs the trailing feature dim to match: any leading batch
    # (here the first two rows) comes back as the batch size.
    back = layout.unpack(flat[:2])
    same_layout = td.clone().pack()[1]
    return {
        "flat shape": list(flat.shape),
        "flat[0]": flat[0].tolist(),
        "layout type": type(layout).__name__,
        "layout.keys (column order)": list(layout.keys),
        "layout.offsets": list(layout.offsets),
        "layout.numel": layout.numel,
        "unpack(flat[:2]) batch_size": list(back.batch_size),
        "unpack(flat[:2]) keys": list(back.keys(True, True)),
        "equal layouts hash equal": hash(layout) == hash(same_layout) and layout == same_layout,
    }
