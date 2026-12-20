"""Lazy stacks of samples with different shapes

From torch-tour tensordict/03, Stacking, lazy stacks and variable-size data. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t03_stacking.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(lazy())
