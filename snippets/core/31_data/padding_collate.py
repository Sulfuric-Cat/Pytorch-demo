"""A padding collate_fn for variable-length sequences

From torch-tour core/31, Datasets and DataLoader. Runs on its own; needs torch.

Generated from src/torch_tour/core/t31_data.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


class Sequences(Dataset):
    """Integer token sequences of random length 1..max_len, with a label: their sum mod 2."""

    def __init__(self, n: int = 32, max_len: int = 10, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        lengths = torch.randint(1, max_len + 1, (n,), generator=g)
        self.items = [torch.randint(1, 10, (int(k),), generator=g) for k in lengths]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        tokens = self.items[index]
        return tokens, int(tokens.sum()) % 2


def pad_collate(batch: list[tuple[torch.Tensor, int]]) -> dict[str, torch.Tensor]:
    """Pad a batch of variable-length sequences to the longest one in the batch.

    default_collate stacks samples with torch.stack, which needs equal shapes.
    Padding per batch (not to a global maximum) wastes the least memory; the
    lengths and a mask tell the model which positions are real.
    """
    sequences, labels = zip(*batch, strict=True)
    lengths = torch.tensor([len(s) for s in sequences])
    # 0 is reserved as the padding token: real tokens are 1..9.
    padded = pad_sequence(list(sequences), batch_first=True, padding_value=0)
    mask = torch.arange(padded.shape[1])[None, :] < lengths[:, None]
    return {"tokens": padded, "lengths": lengths, "mask": mask, "labels": torch.tensor(labels)}


def padding_collate(batch_size: int = 6, max_len: int = 10, seed: int = 0) -> dict[str, Any]:
    """default_collate cannot stack sequences of different lengths; a custom collate_fn pads them."""
    dataset = Sequences(32, max_len=max_len, seed=seed)
    try:
        # The default collate_fn stacks, and stacking needs equal lengths.
        next(iter(DataLoader(dataset, batch_size=batch_size)))
        default_result = "worked"
    except RuntimeError as err:
        default_result = "RuntimeError: " + str(err).splitlines()[0]
    batch = next(iter(DataLoader(dataset, batch_size=batch_size, collate_fn=pad_collate)))
    mask = batch["mask"]
    return {
        "default_collate": default_result,
        "padded tokens": batch["tokens"],
        "mask": mask,
        "lengths": batch["lengths"].tolist(),
        "labels": batch["labels"].tolist(),
        "padded shape": tuple(batch["tokens"].shape),
        "fraction of padding": float(1 - mask.float().mean()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(padding_collate())
