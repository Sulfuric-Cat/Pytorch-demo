"""tensordict/01 · TensorDict basics: batch size, keys, indexing.

A training loop rarely moves one tensor around: an observation, an action, a
reward and a "done" flag travel together, and every one of them has to be
indexed, reshaped, moved to a device and stacked in the same way. A TensorDict
is a dictionary of tensors that also has a batch size: the leading dimensions
that all its entries share. Every shape operation acts on those batch
dimensions only, so one call reshapes or indexes the whole bundle and the
feature dimensions of each entry stay as they are.

Docs: https://docs.pytorch.org/tensordict/stable/reference/tensordict.html
      https://docs.pytorch.org/tensordict/stable/overview.html
      https://docs.pytorch.org/tensordict/stable/tutorials/tensordict_keys.html
      https://docs.pytorch.org/tensordict/stable/tutorials/tensordict_shapes.html
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import torch
from torch import nn

from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

tensordict = optional_import("tensordict")
td_utils = optional_import("tensordict.utils")

_TD = "tensordict.TensorDict"

TOPIC = Topic(
    id="tensordict/01",
    title="TensorDict basics: batch size, keys, indexing",
    summary=(
        "Building a TensorDict from dicts, keywords, modules, dataclasses, named tuples, "
        "pytrees and NumPy structured arrays; the batch-size rule; nested keys and the "
        "tuple-key syntax; locking; indexing and reshaping the batch dimensions; apply, "
        "arithmetic, reductions and group_by; select, exclude, update and set versus set_; "
        "and the small utilities (assert_close, print options, timeit, expand_right)."
    ),
    requires=("lib:tensordict",),
    apis=(
        Api(_TD),
        Api("tensordict.TensorDictBase"),
        Api("tensordict.TensorCollection"),
        Api("tensordict.NestedKey"),
        Api("tensordict.KEY_SEPARATOR"),
        Api("tensordict.from_dict"),
        Api("tensordict.fromkeys"),
        Api("tensordict.from_module"),
        Api("tensordict.from_dataclass"),
        Api("tensordict.from_namedtuple"),
        Api("tensordict.from_pytree"),
        Api("tensordict.from_struct_array"),
        Api(f"{_TD}.from_dict"),
        Api(f"{_TD}.from_dataclass"),
        Api(f"{_TD}.batch_size"),
        Api(f"{_TD}.batch_dims"),
        Api(f"{_TD}.names"),
        Api(f"{_TD}.auto_batch_size_"),
        Api(f"{_TD}.numel"),
        Api(f"{_TD}.keys"),
        Api(f"{_TD}.items"),
        Api(f"{_TD}.get"),
        Api(f"{_TD}.get_at"),
        Api(f"{_TD}.set_at_"),
        Api(f"{_TD}.flatten_keys"),
        Api(f"{_TD}.unflatten_keys"),
        Api(f"{_TD}.to_dict"),
        Api(f"{_TD}.to_pytree"),
        Api(f"{_TD}.to_namedtuple"),
        Api(f"{_TD}.to_struct_array"),
        Api("tensordict.unravel_key"),
        Api("tensordict.unravel_key_list"),
        Api(f"{_TD}.lock_"),
        Api(f"{_TD}.unlock_"),
        Api(f"{_TD}.is_locked"),
        Api(f"{_TD}.reshape"),
        Api(f"{_TD}.view"),
        Api(f"{_TD}.permute"),
        Api(f"{_TD}.transpose"),
        Api(f"{_TD}.unsqueeze"),
        Api(f"{_TD}.squeeze"),
        Api(f"{_TD}.flatten"),
        Api(f"{_TD}.unflatten"),
        Api(f"{_TD}.expand"),
        Api(f"{_TD}.split"),
        Api(f"{_TD}.unbind"),
        Api(f"{_TD}.chunk"),
        Api(f"{_TD}.apply"),
        Api(f"{_TD}.apply_"),
        Api(f"{_TD}.named_apply"),
        Api(f"{_TD}.filter_empty_"),
        Api(f"{_TD}.sum"),
        Api(f"{_TD}.mean"),
        Api(f"{_TD}.norm"),
        Api(f"{_TD}.max"),
        Api(f"{_TD}.all"),
        Api(f"{_TD}.any"),
        Api(f"{_TD}.abs"),
        Api(f"{_TD}.exp"),
        Api(f"{_TD}.clamp"),
        Api(f"{_TD}.mul_"),
        Api(f"{_TD}.lerp"),
        Api(f"{_TD}.where"),
        Api("tensordict.group_by"),
        Api(f"{_TD}.select"),
        Api(f"{_TD}.exclude"),
        Api(f"{_TD}.split_keys"),
        Api(f"{_TD}.update"),
        Api(f"{_TD}.update_"),
        Api(f"{_TD}.set"),
        Api(f"{_TD}.set_"),
        Api(f"{_TD}.setdefault"),
        Api(f"{_TD}.pop"),
        Api(f"{_TD}.rename_key_"),
        Api(f"{_TD}.del_"),
        Api(f"{_TD}.clone"),
        Api("tensordict.is_tensor_collection"),
        Api("tensordict.assert_close"),
        Api("tensordict.set_printoptions"),
        Api("tensordict.get_printoptions"),
        Api("tensordict.utils.timeit"),
        Api("tensordict.utils.expand_right"),
        Api("tensordict.utils.expand_as_right"),
    ),
    docs=(
        "https://docs.pytorch.org/tensordict/stable/overview.html",
        "https://docs.pytorch.org/tensordict/stable/tutorials/tensordict_keys.html",
        "https://docs.pytorch.org/tensordict/stable/tutorials/tensordict_shapes.html",
        "https://docs.pytorch.org/tensordict/stable/tutorials/tensordict_slicing.html",
        "https://docs.pytorch.org/tensordict/stable/tutorials/tensordict_manipulation.html",
    ),
)


@dataclass
class Transition:
    """A plain dataclass, the kind of record many RL codebases already have."""

    obs: torch.Tensor
    reward: torch.Tensor


class Pair(NamedTuple):
    """A named tuple; from_namedtuple keeps its field names as keys."""

    left: torch.Tensor
    right: torch.Tensor


def _rollout(envs: int = 3, steps: int = 4, obs_dim: int = 5, seed: int = 0) -> Any:
    """A tiny rollout: `envs` environments times `steps` time steps."""
    g = torch.Generator().manual_seed(seed)
    return tensordict.TensorDict(
        obs=torch.randn(envs, steps, obs_dim, generator=g),
        action=torch.randint(0, 3, (envs, steps), generator=g),
        reward=torch.randn(envs, steps, 1, generator=g),
        next={"obs": torch.randn(envs, steps, obs_dim, generator=g)},
        batch_size=[envs, steps],
    )


def _shapes(td: Any) -> dict[str, list[int]]:
    """Full shape of every leaf, under its dotted key, for display."""
    return {
        ".".join(k) if isinstance(k, tuple) else k: list(v.shape)
        for k, v in td.items(include_nested=True, leaves_only=True)
    }


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------


@demo("Nine ways to build a TensorDict")
def construction(auto_batch_size: bool = True) -> dict[str, Any]:
    """Every constructor ends in the same object; they differ in where the data comes from.

    `TensorDict(...)` needs an explicit `batch_size` (empty by default), while
    the `from_*` helpers can infer one with `auto_batch_size=True`: the
    longest prefix of dimensions that every leaf shares.
    """
    TensorDict = tensordict.TensorDict
    obs, reward = torch.zeros(4, 3), torch.zeros(4, 1)
    model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1))
    record = np.zeros(4, dtype=[("x", np.float32), ("count", np.int64)])
    built = {
        # A dict and keyword arguments are equivalent; a nested dict becomes a
        # nested TensorDict with the same batch size.
        "TensorDict(dict, batch_size=[4])": TensorDict(
            {"obs": obs, "meta": {"reward": reward}}, batch_size=[4]
        ),
        "TensorDict(**kwargs)": TensorDict(obs=obs, reward=reward, batch_size=[4]),
        "from_dict": tensordict.from_dict(
            {"obs": obs, "reward": reward}, auto_batch_size=auto_batch_size
        ),
        # The classmethod and the function are the same thing.
        "TensorDict.from_dict(batch_dims=1)": TensorDict.from_dict(
            {"obs": obs, "reward": reward}, batch_dims=1
        ),
        # fromkeys fills every key with one value, like dict.fromkeys.
        "fromkeys": tensordict.fromkeys(["obs", ("next", "obs")], 0.0),
        # The parameters of a module, keyed by the module's attribute path. The
        # ReLU at index 1 has no parameters, so there is no key "1".
        "from_module": tensordict.from_module(model),
        # The function tensordict.from_dataclass builds a tensorclass (topic
        # 02) named after the dataclass; the TensorDict classmethod of the
        # same name builds a plain TensorDict.
        "TensorDict.from_dataclass": TensorDict.from_dataclass(
            Transition(obs, reward), auto_batch_size=auto_batch_size
        ),
        "from_dataclass (a tensorclass)": tensordict.from_dataclass(
            Transition(obs, reward), auto_batch_size=auto_batch_size
        ),
        "from_namedtuple": tensordict.from_namedtuple(
            Pair(obs, reward), auto_batch_size=auto_batch_size
        ),
        # A pytree keeps its container types in "_pytree_type" entries so that
        # to_pytree() can rebuild lists and tuples, not only dicts.
        "from_pytree": tensordict.from_pytree({"pair": (obs, reward)}),
        # NumPy structured arrays become one entry per field.
        "from_struct_array": tensordict.from_struct_array(record),
    }
    return {
        name: {"type": type(td).__name__, "batch_size": list(td.batch_size), "leaves": _shapes(td)}
        for name, td in built.items()
    }


@demo("The batch-size rule")
def batch_size_rule(envs: int = 3, steps: int = 4, batch_dims: int = 2) -> dict[str, Any]:
    """The batch size must be a prefix of the shape of every entry.

    Everything after the batch dimensions is that entry's own feature shape,
    and the entries may disagree there. Indexing, reshaping and stacking only
    touch the batch dimensions, which is why they must be common to all.
    """
    td = _rollout(envs, steps)
    full = td.batch_size
    out: dict[str, Any] = {"leaf shapes": _shapes(td), "batch_size": list(full)}
    # Shrinking the batch size is always allowed: fewer shared dims is still a prefix.
    td.batch_size = full[:batch_dims]
    out[f"batch_size set to the first {batch_dims} dims"] = list(td.batch_size)
    out["batch_dims, numel()"] = (td.batch_dims, td.numel())
    out["layout"] = {k: (list(v), td.batch_dims) for k, v in _shapes(td).items()}
    # auto_batch_size_ grows it back to the longest common prefix.
    out["auto_batch_size_()"] = list(td.auto_batch_size_().batch_size)
    try:
        # (steps, envs) is not a prefix of (envs, steps, ...): rejected.
        td.batch_size = [steps, envs] if steps != envs else [envs + 1]
    except RuntimeError as err:
        out["setting a non-prefix batch size"] = f"RuntimeError: {str(err).splitlines()[0]}"
    try:
        td["bad"] = torch.zeros(envs + 1)
    except RuntimeError as err:
        out["adding an entry with the wrong leading dims"] = f"RuntimeError: {err}"
    # Batch dimensions can carry names, as in named tensors.
    named = tensordict.TensorDict(
        obs=torch.zeros(envs, steps, 5), batch_size=[envs, steps], names=["env", "time"]
    )
    out["names"] = named.names
    return out


@demo("Nested keys and the tuple-key syntax")
def nested_keys() -> dict[str, Any]:
    """A nested TensorDict is addressed with a tuple of strings.

    `td["next", "obs"]` reads the "obs" entry of the nested "next" TensorDict.
    flatten_keys turns the tree into flat keys joined by a separator (useful
    for logging or for formats without nesting); unflatten_keys reverses it.
    """
    td = _rollout()
    NestedKey = tensordict.NestedKey
    flat = td.flatten_keys()
    out: dict[str, Any] = {
        "keys()": list(td.keys()),
        "keys(include_nested=True)": list(td.keys(include_nested=True)),
        "keys(True, leaves_only=True)": list(td.keys(True, leaves_only=True)),
        'td["next", "obs"] is td.get(("next", "obs"))': td["next", "obs"]
        is td.get(("next", "obs")),
        'td["next"]["obs"] is the same tensor': td["next"]["obs"] is td["next", "obs"],
        # get() returns None for a missing key (or the default you pass).
        'td.get("missing")': repr(td.get("missing")),
        'td.get("missing", 0)': td.get("missing", 0),
        # NestedKey is a type for annotations and isinstance checks.
        'isinstance(("a", "b"), NestedKey)': isinstance(("a", "b"), NestedKey),
        'isinstance(("a", 1), NestedKey)': isinstance(("a", 1), NestedKey),
        # Tuples of tuples flatten to one key.
        'unravel_key(("a", ("b", ("c",))))': tensordict.unravel_key(("a", ("b", ("c",)))),
        "unravel_key_list": tensordict.unravel_key_list(["a", ("b", ("c",))]),
        "KEY_SEPARATOR": tensordict.KEY_SEPARATOR,
        "flatten_keys()": list(flat.keys()),
        'flatten_keys("/")': list(td.flatten_keys("/").keys()),
        "unflatten_keys() round trip": sorted(flat.unflatten_keys().keys(True, True), key=str)
        == sorted(td.keys(True, True), key=str),
        # The leaves are shared, not copied, by flatten_keys.
        "flatten_keys shares the tensors": flat["next.obs"] is td["next", "obs"],
    }
    out["tree"] = [
        (k if isinstance(k, tuple) else (k,), list(v.shape[td.batch_dims :]))
        for k, v in td.items(include_nested=True, leaves_only=True)
    ]
    return out


@demo("Locking: a fixed set of keys")
def locking() -> dict[str, Any]:
    """A locked TensorDict refuses new keys and deletions but allows in-place writes.

    Locking catches typos (`td["rewrad"] = ...` silently adding a key) and lets
    code that caches keys rely on them. Modules and environments in TorchRL
    lock their outputs for this reason.
    """
    td = _rollout().lock_()
    out: dict[str, Any] = {
        "is_locked": td.is_locked,
        # The lock propagates to nested tensordicts.
        'td["next"].is_locked': td["next"].is_locked,
    }
    try:
        td["rewrad"] = torch.zeros(3, 4, 1)
    except RuntimeError as err:
        out["adding a key"] = f"RuntimeError: {err}"
    # set_ writes into the existing tensor, so the key set does not change.
    before = td["reward"]
    td.set_("reward", torch.ones(3, 4, 1))
    out['set_("reward", ...) on a locked td'] = "allowed, same tensor: " + str(
        td["reward"] is before
    )
    # unlock_ works as a context manager that relocks on exit.
    with td.unlock_():
        td["done"] = torch.zeros(3, 4, dtype=torch.bool)
        out["inside `with td.unlock_()`"] = td.is_locked
    out["after the with block"] = td.is_locked
    out["keys now"] = list(td.keys())
    return out


@demo("Indexing and slicing the batch")
def indexing(index: str = "td[0]") -> dict[str, Any]:
    """Every tensor-style index applies to the batch dimensions of every entry.

    Integers and slices give views (no copy), integer tensors and boolean masks
    give copies, exactly as for a tensor. Assigning a TensorDict to an index
    writes every entry at once.
    """
    td = _rollout()
    mask = td["action"] == 0
    choices = {
        "td[0]": lambda: td[0],
        "td[:, 1:3]": lambda: td[:, 1:3],
        "td[..., -1]": lambda: td[..., -1],
        "td[None]": lambda: td[None],
        "td[torch.tensor([2, 0])]": lambda: td[torch.tensor([2, 0])],
        "td[action == 0] (boolean mask)": lambda: td[mask],
    }
    sub = choices[index]()
    out: dict[str, Any] = {
        "index": index,
        "batch_size before": list(td.batch_size),
        "batch_size after": list(sub.batch_size),
        "leaf shapes after": _shapes(sub),
        # Basic indexing returns views: writing through them changes td.
        "obs shares memory with td": sub["obs"].untyped_storage().data_ptr()
        == td["obs"].untyped_storage().data_ptr(),
    }
    # get_at reads one entry at an index without indexing the whole tensordict.
    out['get_at("action", (1, 2))'] = int(td.get_at("action", (1, 2)))
    td.set_at_("reward", torch.full((4, 1), 9.0), 0)
    out['after set_at_("reward", 9, 0): reward[0]'] = td["reward"][0, :, 0].tolist()
    # Assigning a TensorDict writes all its entries at that index.
    td[1] = td[1].apply(torch.zeros_like)
    out["after td[1] = zeros: obs[1].abs().sum()"] = float(td["obs"][1].abs().sum())
    return out


@demo("Reshaping the batch dimensions")
def reshaping(op: str = "reshape(-1)") -> dict[str, Any]:
    """Shape operations rewrite the batch dimensions and carry each entry's features along.

    `td.reshape(-1)` on a (3, 4) batch turns obs (3, 4, 5) into (12, 5) and
    action (3, 4) into (12,): one call, consistent for every entry.
    """
    td = _rollout()
    ops = {
        "reshape(-1)": lambda: td.reshape(-1),
        "view(12)": lambda: td.view(12),
        "permute(1, 0)": lambda: td.permute(1, 0),
        "transpose(0, 1)": lambda: td.transpose(0, 1),
        "unsqueeze(0)": lambda: td.unsqueeze(0),
        "unsqueeze(-1).squeeze(-1)": lambda: td.unsqueeze(-1).squeeze(-1),
        "flatten(0, 1)": lambda: td.flatten(0, 1),
        "flatten(0, 1).unflatten(0, (2, 6))": lambda: td.flatten(0, 1).unflatten(0, (2, 6)),
        "expand(2, 3, 4)": lambda: td.expand(2, 3, 4),
    }
    result = ops[op]()
    return {
        "op": op,
        "batch_size": f"{list(td.batch_size)} -> {list(result.batch_size)}",
        "leaf shapes": {k: f"{_shapes(td)[k]} -> {v}" for k, v in _shapes(result).items()},
        # view, permute, transpose, unsqueeze and expand never copy.
        "obs shares storage": result["obs"].untyped_storage().data_ptr()
        == td["obs"].untyped_storage().data_ptr(),
        # Splitting along a batch dim gives tensordicts, not tensors.
        "split(2, dim=1) sizes": [list(p.batch_size) for p in td.split(2, dim=1)],
        "unbind(0) count": len(td.unbind(0)),
        "chunk(3, dim=0) sizes": [list(p.batch_size) for p in td.chunk(3, dim=0)],
    }


@demo("apply, apply_ and named_apply")
def apply_family(scale: float = 2.0) -> dict[str, Any]:
    """Run a function on every leaf; the result keeps the tree structure.

    apply is the tensordict version of a dict comprehension over every
    (nested) leaf. Returning None drops a leaf, other tensordicts can be passed
    to get matching leaves side by side, and `batch_size=` lets the function
    change the batch shape.
    """
    td = _rollout()
    out: dict[str, Any] = {}
    scaled = td.apply(lambda x: x * scale if x.is_floating_point() else x)
    out["apply(x * scale): reward[0, 0]"] = (
        float(td["reward"][0, 0]),
        float(scaled["reward"][0, 0]),
    )
    # Leaves of a second tensordict arrive as extra arguments, matched by key.
    diff = td.apply(
        lambda a, b: (a - b).abs().max() if a.is_floating_point() else None, scaled, batch_size=[]
    )
    out["apply(fn, other): max |td - scaled|"] = {k: float(v) for k, v in diff.items(True, True)}
    # Returning None removes the leaf; filter_empty drops emptied sub-tensordicts.
    floats = td.apply(lambda x: x if x.is_floating_point() else None)
    out["apply returning None for ints: keys"] = list(floats.keys(True, True))
    # named_apply also passes the key, here as a tuple for nested entries.
    seen: list[Any] = []

    def visit(name: Any, x: torch.Tensor) -> torch.Tensor:
        seen.append(name)
        # A top-level key arrives as a string, a nested one as a tuple.
        leaf = name[-1] if isinstance(name, tuple) else name
        return x.mean(-1) if leaf == "obs" else x

    pooled = td.named_apply(visit, nested_keys=True)
    out["named_apply visited"] = seen
    out["named_apply: obs pooled over features"] = _shapes(pooled)
    # A function that removes the batch dims needs a new batch_size.
    summary = td.apply(lambda x: x.float().mean((0, 1)), batch_size=[])
    out["apply(mean over batch, batch_size=[])"] = _shapes(summary)
    # apply_ rewrites the leaves in place: same tensors, new values.
    before = td["reward"]
    td.apply_(lambda x: x.clamp(min=0) if x.is_floating_point() else x)
    out["apply_ keeps the tensor objects"] = td["reward"] is before
    out["min reward after apply_(clamp)"] = float(td["reward"].min())
    # exclude leaves an empty "next"; filter_empty_ removes it.
    emptied = td.exclude(("next", "obs"))
    out["after exclude(('next', 'obs'))"] = list(emptied.keys())
    out["after filter_empty_()"] = list(emptied.filter_empty_().keys())
    return out


@demo("Arithmetic, comparisons and reductions")
def arithmetic(dim: str = "0") -> dict[str, Any]:
    """Math on a TensorDict runs leaf by leaf; reductions can collapse the batch too.

    Binary operations match leaves by key. A reduction over batch dims
    (`dim=0`) returns a TensorDict with a smaller batch; `dim="feature"`
    reduces each leaf over its own feature dims instead; `reduce=True` sums
    everything into one tensor.
    """
    g = torch.Generator().manual_seed(0)
    td = tensordict.TensorDict(
        a=torch.randn(3, 4, generator=g),
        b={"c": torch.randn(3, 4, 2, generator=g)},
        batch_size=[3, 4],
    )
    other = td.clone()
    other.mul_(0.5)
    reductions = {
        "0": lambda: td.sum(dim=0),
        "1": lambda: td.sum(dim=1),
        "(0, 1)": lambda: td.sum(dim=(0, 1)),
        '"feature"': lambda: td.sum(dim="feature"),
        "None (all)": lambda: td.sum(),
    }
    reduced = reductions[dim]()
    eq = td == td.clone()
    return {
        # Float rounding makes (x + 1) - x differ from 1 in the last bits,
        # hence a tolerance rather than ==.
        "(td + 1) - td is 1 for every leaf": bool(
            ((td + 1) - td - 1).abs().max(reduce=True) < 1e-6
        ),
        "td * other matches leaf by leaf": bool(
            torch.equal((td * other)["b", "c"], td["b", "c"] * other["b", "c"])
        ),
        "abs().exp().clamp(max=2): max": float(td.abs().exp().clamp(max=2).max(reduce=True)),
        "lerp(other, 0.5) halfway": bool(
            torch.allclose(td.lerp(other, 0.5)["a"], (td["a"] + other["a"]) / 2)
        ),
        # where picks per element between two tensordicts using a mask.
        "where(a > 0, td, 0): negatives zeroed": float(
            td.where(td["a"] > 0, 0.0)["a"].clamp(max=0).abs().sum()
        ),
        # == gives a TensorDict of booleans; .all() collapses it to a bool.
        "type(td == td.clone())": type(eq).__name__,
        "(td == td.clone()).all()": bool(eq.all()),
        "(td > 0).any()": bool((td > 0).any()),
        f"sum(dim={dim}) batch_size": list(reduced.batch_size),
        f"sum(dim={dim}) leaf shapes": _shapes(reduced),
        "mean(reduce=True)": float(td.mean(reduce=True)),
        "norm() per leaf": {k: round(float(v), 3) for k, v in td.norm().items(True, True)},
    }


@demo("group_by: split rows by the value of an entry")
def grouping(n: int = 10, groups: int = 3, seed: int = 0) -> dict[str, Any]:
    """group_by gathers the rows that share a value, like a SQL GROUP BY.

    Each group is a TensorDict of its rows, in their original order. Useful to
    compute per-task or per-episode statistics from one flat batch.
    """
    g = torch.Generator().manual_seed(seed)
    td = tensordict.TensorDict(
        task=torch.randint(0, groups, (n,), generator=g),
        reward=torch.arange(float(n)),
        batch_size=[n],
    )
    # One call instead of a mask per value: the rows are gathered once and
    # the groups are views of that gathered copy. The group sizes are read on
    # the host, so this belongs in eager code, not inside torch.compile.
    values, parts = tensordict.group_by(td, "task")
    return {
        "task column": td["task"].tolist(),
        "values (sorted unique)": values.tolist(),
        "rewards per group": {
            int(v): p["reward"].tolist() for v, p in zip(values, parts, strict=True)
        },
        "mean reward per group": {
            int(v): float(p["reward"].mean()) for v, p in zip(values, parts, strict=True)
        },
    }


@demo("select, exclude, update and set versus set_")
def editing() -> dict[str, Any]:
    """Pick, drop and write keys, and know when a write replaces the tensor.

    `set` (and `td[key] = value`) stores the new tensor object: old references
    no longer see the TensorDict. `set_` and `update_` copy into the existing
    tensor in place: references stay valid and autograd/compile see the same
    storage, but the key must already exist.
    """
    td = _rollout()
    out: dict[str, Any] = {
        'select("obs", ("next", "obs"))': list(td.select("obs", ("next", "obs")).keys(True, True)),
        'exclude("obs")': list(td.exclude("obs").keys()),
        # split_keys returns the selected part and the rest in one call.
        'split_keys(["obs"])': [list(p.keys()) for p in td.split_keys(["obs"])],
    }
    # Both select and exclude return new TensorDicts holding the same tensors.
    out["select shares tensors"] = td.select("obs")["obs"] is td["obs"]

    ref = td["reward"]
    td.set("reward", torch.ones(3, 4, 1))
    out["after set: old reference is td['reward']"] = ref is td["reward"]
    out["after set: old reference mean (unchanged)"] = round(float(ref.mean()), 3)

    ref = td["reward"]
    td.set_("reward", torch.full((3, 4, 1), 7.0))
    out["after set_: old reference is td['reward']"] = ref is td["reward"]
    out["after set_: old reference sees 7"] = float(ref.mean())
    try:
        td.set_("missing", torch.zeros(3, 4))
    except KeyError as err:
        out["set_ on a missing key"] = f"KeyError: {err}"

    # update adds and replaces keys; update_ only writes into existing ones.
    td.update({"done": torch.zeros(3, 4, dtype=torch.bool)})
    out["update added"] = "done" in td
    try:
        td.update_({"new": torch.zeros(3, 4)})
    except KeyError as err:
        out["update_ with a new key"] = f"KeyError: {err}"
    out["setdefault returns the existing tensor"] = td.setdefault("done", None) is td["done"]
    out["pop returns the tensor"] = list(td.pop("done").shape)
    td.rename_key_("action", "act")
    td.del_(("next", "obs"))
    out["keys after rename_key_ and del_"] = list(td.keys(True))
    # clone copies the tensors; a clone never shares memory with its source.
    out["clone shares obs"] = td.clone()["obs"].data_ptr() == td["obs"].data_ptr()
    return out


@demo("Converting back: to_dict, to_pytree, to_namedtuple, to_struct_array")
def converting_back() -> dict[str, Any]:
    """The exits mirror the entrances, so a TensorDict can be handed to code that expects plain types."""
    td = tensordict.TensorDict(x=torch.arange(3.0), y={"z": torch.ones(3, 2)}, batch_size=[3])
    as_dict = td.to_dict()
    tree = td.to_pytree()
    nt = td.to_namedtuple()
    flat = td.flatten_keys("_")
    arr = flat.to_struct_array()
    return {
        "to_dict()": {k: type(v).__name__ for k, v in as_dict.items()},
        "to_pytree() types": {k: type(v).__name__ for k, v in tree.items()},
        "to_namedtuple() fields": list(type(nt)._fields),
        "to_namedtuple().y.z shape": list(nt.y.z.shape),
        # Structured arrays have no nesting, hence flatten_keys first.
        "to_struct_array() dtype": str(arr.dtype),
    }


@demo("TensorCollection, assert_close, print options, timeit, expand_right")
def utilities(repeat: int = 50) -> dict[str, Any]:
    """Helpers that make tensordict code easier to test, read and profile."""
    td = _rollout()
    out: dict[str, Any] = {
        # TensorCollection is the common base of TensorDict and TensorClass
        # subclasses; is_tensor_collection also recognises @tensorclass types.
        "isinstance(td, TensorCollection)": isinstance(td, tensordict.TensorCollection),
        "isinstance(td, TensorDictBase)": isinstance(td, tensordict.TensorDictBase),
        "is_tensor_collection(td)": tensordict.is_tensor_collection(td),
        "is_tensor_collection(tensor)": tensordict.is_tensor_collection(torch.zeros(1)),
    }
    floats = td.select("obs", "reward")
    tensordict.assert_close(floats, floats.clone())
    out["assert_close(td, td.clone())"] = "passes"
    try:
        tensordict.assert_close(floats, floats + 1e-3)
    except AssertionError as err:
        out["assert_close(td, td + 1e-3)"] = "AssertionError: " + str(err).splitlines()[0]

    # set_printoptions is a context manager: the defaults come back after it.
    default_repr = repr(td["next"])
    with tensordict.set_printoptions(compact=False, show_device=False):
        detailed = repr(td["next"])
        inside = tensordict.get_printoptions()["compact"]
    out["repr, default (compact)"] = default_repr
    out["repr with compact=False"] = detailed
    out["compact inside / after"] = (inside, tensordict.get_printoptions()["compact"])

    # timeit accumulates named timings in a class-level registry and reports
    # them through the "tensordict" logger. Capture that logger briefly
    # instead of letting it print, and restore it afterwards.
    timeit = td_utils.timeit
    lines: list[str] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(record.getMessage())

    logger = logging.getLogger("tensordict")
    saved = (logger.handlers[:], logger.level)
    try:
        timeit.erase()
        for _ in range(repeat):
            with timeit("tour/reshape"):
                td.reshape(-1)
            with timeit("tour/clone"):
                td.clone()
        logger.handlers = [_Collect()]
        logger.setLevel(logging.INFO)
        timeit.print()
    finally:
        logger.handlers = saved[0]
        logger.setLevel(saved[1])
        timeit.erase()
    out["timeit.print()"] = [line for line in lines if line.startswith("tour/")]

    # expand_right broadcasts by adding dims on the right (torch broadcasting
    # adds them on the left): a per-sample weight times a per-sample feature map.
    weight = torch.arange(3.0)
    out["expand_right((3,), (3, 2, 4)).shape"] = list(
        td_utils.expand_right(weight, (3, 2, 4)).shape
    )
    out["expand_as_right((3,), x of (3, 2)).shape"] = list(
        td_utils.expand_as_right(weight, torch.zeros(3, 2)).shape
    )
    return out
