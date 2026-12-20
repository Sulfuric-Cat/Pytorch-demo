"""A custom sampler that batches similar lengths

From torch-tour core/31, Datasets and DataLoader. Runs on its own; needs torch.

Generated from src/torch_tour/core/t31_data.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Sampler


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


class BucketBatchSampler(Sampler[list[int]]):
    """A custom batch sampler: batches of sequences of similar length.

    Shuffle all indices, cut them into pools of `pool` batches, sort each pool
    by length and cut it into batches, then shuffle the batches. Randomness
    survives, and padding shrinks because neighbours have similar lengths.
    """

    def __init__(
        self, lengths: Sequence[int], batch_size: int, pool: int = 4, seed: int = 0
    ) -> None:
        self.lengths, self.batch_size, self.pool = list(lengths), batch_size, pool
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self) -> Iterator[list[int]]:
        order = torch.randperm(len(self.lengths), generator=self.generator).tolist()
        size = self.batch_size * self.pool
        batches = []
        for start in range(0, len(order), size):
            chunk = sorted(order[start : start + size], key=self.lengths.__getitem__)
            batches += [
                chunk[i : i + self.batch_size] for i in range(0, len(chunk), self.batch_size)
            ]
        for i in torch.randperm(len(batches), generator=self.generator).tolist():
            yield batches[i]

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


def bucket_sampler(batch_size: int = 8, pool: int = 4, seed: int = 0) -> dict[str, Any]:
    """Compare the padding of random batches with that of length-bucketed batches."""
    dataset = Sequences(128, max_len=30, seed=seed)
    lengths = [len(dataset.items[i]) for i in range(len(dataset))]

    def padding(loader: DataLoader) -> tuple[float, list[list[int]]]:
        real = total = 0
        shown = []
        for batch in loader:
            real += int(batch["mask"].sum())
            total += batch["mask"].numel()
            shown.append(batch["lengths"].tolist())
        return 1 - real / total, shown

    # The baseline: plain shuffling, so neighbours have unrelated lengths.
    random_batches = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=pad_collate,
        generator=torch.Generator().manual_seed(seed),
    )
    # batch_sampler= hands the DataLoader whole batches of indices; it then
    # must not also get batch_size, shuffle, sampler or drop_last.
    bucketed = DataLoader(
        dataset,
        batch_sampler=BucketBatchSampler(lengths, batch_size, pool=pool, seed=seed),
        collate_fn=pad_collate,
    )
    random_padding, random_lengths = padding(random_batches)
    bucket_padding, bucket_lengths = padding(bucketed)
    return {
        "padding fraction, shuffled batches": random_padding,
        "padding fraction, bucketed batches": bucket_padding,
        "lengths in the first 4 shuffled batches": random_lengths[:4],
        "lengths in the first 4 bucketed batches": bucket_lengths[:4],
        "every index once per epoch": sorted(i for b in bucketed.batch_sampler for i in b)
        == list(range(len(dataset))),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(bucket_sampler())
