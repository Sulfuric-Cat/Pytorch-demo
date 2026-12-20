"""opacus/04 · Validation, DP layers and memory.

Not every model can be trained with DP-SGD as written. Batch norm mixes
examples, and some torch modules (the fused LSTM, GRU and RNN, and
MultiheadAttention) hide their parameters from the per-sample gradient
hooks. Opacus's ModuleValidator finds such modules and replaces them with
private-safe equivalents (GroupNorm, DPLSTM, ...). The data side matters
too: the privacy analysis assumes Poisson sampling, where the batch size
itself is random, and BatchMemoryManager splits large logical batches into
physical ones that fit in memory without changing the privacy accounting.

Docs: https://opacus.ai/api/validator.html
      https://opacus.ai/api/dp_rnn.html
      https://opacus.ai/api/dp_multihead_attention.html
      https://opacus.ai/api/data_loader.html
      https://opacus.ai/api/batch_memory_manager.html
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from torch_tour.ecosystem.opacus.t01_privacy_engine import (
    doc,
    mlp,
    moon_splits,
    new_engine,
    one_thread,
    quiet,
)
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

opacus = optional_import("opacus")
validators = optional_import("opacus.validators")
layers = optional_import("opacus.layers")
data_loader = optional_import("opacus.data_loader")
uniform_sampler = optional_import("opacus.utils.uniform_sampler")
batch_memory = optional_import("opacus.utils.batch_memory_manager")
packed = optional_import("opacus.utils.packed_sequences")

_MV = "opacus.validators.module_validator.ModuleValidator"
_PE = "opacus.privacy_engine.PrivacyEngine"
_RNN = "opacus.layers.dp_rnn."

TOPIC = Topic(
    id="opacus/04",
    title="Validation, DP layers and memory",
    summary=(
        "ModuleValidator.validate, fix and is_valid on a model with batch norm and an LSTM; "
        "DPLSTM, DPGRU, DPRNN and DPMultiheadAttention compared with their torch counterparts "
        "and checked for per-sample gradients; Poisson sampling with DPDataLoader and "
        "UniformWithReplacementSampler; and BatchMemoryManager splitting logical batches."
    ),
    requires=("lib:opacus",),
    apis=(
        Api("opacus.validators.ModuleValidator", url=doc("validator.html", _MV)),
        Api(
            "opacus.validators.ModuleValidator.validate",
            url=doc("validator.html", f"{_MV}.validate"),
        ),
        Api("opacus.validators.ModuleValidator.fix", url=doc("validator.html", f"{_MV}.fix")),
        Api(
            "opacus.validators.ModuleValidator.is_valid",
            url=doc("validator.html", f"{_MV}.is_valid"),
        ),
        Api(
            "opacus.validators.ModuleValidator.fix_and_validate",
            url=doc("validator.html", f"{_MV}.fix_and_validate"),
        ),
        Api(
            "opacus.PrivacyEngine.is_compatible",
            url=doc("privacy_engine.html", f"{_PE}.is_compatible"),
        ),
        Api(
            "opacus.PrivacyEngine.get_compatible_module",
            url=doc("privacy_engine.html", f"{_PE}.get_compatible_module"),
        ),
        Api("opacus.layers.DPLSTM", url=doc("dp_rnn.html", _RNN + "DPLSTM")),
        Api("opacus.layers.DPGRU", url=doc("dp_rnn.html", _RNN + "DPGRU")),
        Api("opacus.layers.DPRNN", url=doc("dp_rnn.html", _RNN + "DPRNN")),
        Api(
            "opacus.layers.DPMultiheadAttention",
            url=doc(
                "dp_multihead_attention.html",
                "opacus.layers.dp_multihead_attention.DPMultiheadAttention",
            ),
        ),
        Api(
            "opacus.utils.packed_sequences.compute_seq_lengths",
            url=doc("utils/packed_sequences.html"),
        ),
        Api(
            "opacus.data_loader.DPDataLoader",
            url=doc("data_loader.html", "opacus.data_loader.DPDataLoader"),
        ),
        Api(
            "opacus.data_loader.DPDataLoader.from_data_loader",
            url=doc("data_loader.html", "opacus.data_loader.DPDataLoader.from_data_loader"),
        ),
        Api(
            "opacus.utils.uniform_sampler.UniformWithReplacementSampler",
            url=doc(
                "utils/uniform_sampler.html",
                "opacus.utils.uniform_sampler.UniformWithReplacementSampler",
            ),
        ),
        Api(
            "opacus.utils.batch_memory_manager.BatchMemoryManager",
            url=doc(
                "batch_memory_manager.html",
                "opacus.utils.batch_memory_manager.BatchMemoryManager",
            ),
        ),
    ),
    docs=(
        "https://opacus.ai/api/validator.html",
        "https://opacus.ai/api/layers.html",
        "https://opacus.ai/api/data_loader.html",
        "https://opacus.ai/api/batch_memory_manager.html",
    ),
)


class NeedsFixing(nn.Module):
    """A model Opacus cannot train as written: batch norm and a fused LSTM."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3, padding=1)
        self.norm = nn.BatchNorm2d(4)
        self.rnn = nn.LSTM(4, 8, batch_first=True)
        self.head = nn.Linear(8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.norm(self.conv(x)))  # (N, 4, H, W)
        seq = h.mean(2).transpose(1, 2)  # rows of the image as a sequence (N, W, 4)
        out, _ = self.rnn(seq)
        return self.head(out[:, -1])


@demo("ModuleValidator: what fix replaces and why")
def validate_and_fix() -> dict[str, Any]:
    """Validate a model, read the reasons, fix it, validate again.

    `validate(strict=False)` returns a list of errors instead of raising.
    `fix` returns a new model: BatchNorm becomes GroupNorm (normalising each
    example on its own) and nn.LSTM becomes DPLSTM (the same computation
    built from Linear layers that the per-sample hooks understand).
    PrivacyEngine exposes the same checks as is_compatible and
    get_compatible_module.
    """
    torch.manual_seed(0)
    model = NeedsFixing()
    with quiet():
        # strict=True would raise on the first problem; False lists them all.
        errors = validators.ModuleValidator.validate(model, strict=False)
        fixed = validators.ModuleValidator.fix(model)
        fixed_too = validators.ModuleValidator.fix_and_validate(NeedsFixing())
        compatible = opacus.PrivacyEngine.get_compatible_module(NeedsFixing())
        x = torch.rand(4, 1, 8, 8)
        out_shape = tuple(fixed(x).shape)
    return {
        "errors": [{"error": type(e).__name__, "message": str(e)[:300]} for e in errors],
        "is_valid before": validators.ModuleValidator.is_valid(model),
        "is_valid after fix": validators.ModuleValidator.is_valid(fixed),
        "PrivacyEngine.is_compatible before": new_engine().is_compatible(
            module=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
            data_loader=DataLoader(TensorDataset(torch.zeros(4, 1, 8, 8)), batch_size=2),
        ),
        "replaced modules": {
            name: f"{type(getattr(model, name)).__name__} -> {type(getattr(fixed, name)).__name__}"
            for name in ("norm", "rnn")
        },
        "fixed model output shape": out_shape,
        "fix_and_validate result is valid": validators.ModuleValidator.is_valid(fixed_too),
        "get_compatible_module result is valid": validators.ModuleValidator.is_valid(compatible),
    }


@demo("DP layers equal their torch counterparts")
def dp_layers(seq_len: int = 6, batch: int = 4, seed: int = 0) -> dict[str, Any]:
    """Load a torch layer's weights into the DP layer and compare outputs.

    The DP layers keep torch's parameter names (via RenameParamsMixin), so a
    torch state dict loads directly. They compute the same function, and
    GradSampleModule can record their per-sample gradients. One finding:
    DPMultiheadAttention in Opacus 1.6.0 matches nn.MultiheadAttention with
    batch_first=False, but with batch_first=True and more than one head it
    reshapes the heads' outputs in the wrong order, so its output differs.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, seq_len, 3, generator=g)
    rows = []
    for torch_cls, dp_cls in (
        (nn.LSTM, layers.DPLSTM),
        (nn.GRU, layers.DPGRU),
        (nn.RNN, layers.DPRNN),
    ):
        torch.manual_seed(seed)
        reference = torch_cls(3, 5, num_layers=2, batch_first=True)
        private = dp_cls(3, 5, num_layers=2, batch_first=True)
        private.load_state_dict(reference.state_dict())
        rows.append(
            {
                "layer": dp_cls.__name__,
                "max |output difference|": float(
                    (reference(x)[0] - private(x)[0]).abs().max().detach()
                ),
                "max |per-sample grad - loop|": _grad_sample_error(
                    private, x, lambda m, inp: m(inp)[0]
                ),
            }
        )
    for batch_first in (False, True):
        torch.manual_seed(seed)
        reference = nn.MultiheadAttention(8, 2, batch_first=batch_first)
        private = layers.DPMultiheadAttention(8, 2, batch_first=batch_first)
        private.load_state_dict(reference.state_dict())
        q = torch.randn(batch, seq_len, 8, generator=g)
        if not batch_first:
            q = q.transpose(0, 1)
        out_ref, w_ref = reference(q, q, q)
        out_dp, w_dp = private(q, q, q)
        rows.append(
            {
                "layer": f"DPMultiheadAttention (batch_first={batch_first})",
                "max |output difference|": float((out_ref - out_dp).abs().max().detach()),
                "max |attention weight difference|": float((w_ref - w_dp).abs().max().detach()),
                "max |per-sample grad - loop|": _grad_sample_error(
                    private, q, lambda m, inp: m(inp, inp, inp)[0], batch_first=batch_first
                ),
            }
        )
    # Packed sequences: DPLSTM accepts them, and compute_seq_lengths recovers
    # each sequence's length from the packed batch_sizes.
    lengths = [6, 4, 3, 1]
    packed_x = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True)
    return {
        "rows": rows,
        "packed batch_sizes": packed_x.batch_sizes.tolist(),
        "compute_seq_lengths": packed.compute_seq_lengths(packed_x.batch_sizes),
    }


def _grad_sample_error(
    module: nn.Module, x: torch.Tensor, call: Any, batch_first: bool = True
) -> float:
    """Largest difference between Opacus's per-sample gradients and a per-example loop.

    `x` is in the layer's own layout; `batch_first` tells Opacus (and the
    loop) which dimension holds the examples.
    """
    params = list(module.parameters())
    dim = 0 if batch_first else 1
    wrapped = opacus.GradSampleModule(module, batch_first=batch_first, loss_reduction="sum")
    with quiet(), one_thread():
        call(wrapped, x).pow(2).sum().backward()
        stored = [p.grad_sample.detach().clone() for p in params]
        # Without the hooks the loop below is plain autograd.
        wrapped.remove_hooks()
        worst = 0.0
        for i in range(x.shape[dim]):
            example = x.narrow(dim, i, 1)
            grads = torch.autograd.grad(call(module, example).pow(2).sum(), params)
            for s, g in zip(stored, grads, strict=True):
                worst = max(worst, float((s[i] - g).abs().max()))
    return worst


@demo("Poisson sampling: the batch size is random")
def poisson_batches(sample_rate: float = 0.01, n: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Each example joins each batch independently with probability q.

    DPDataLoader.from_data_loader turns an ordinary loader into one that
    samples like this (q = batch_size / N), through the batch sampler
    UniformWithReplacementSampler. Batch sizes then follow a Binomial(N, q)
    distribution, an epoch has 1/q batches, and an empty batch is possible.
    The accountant's guarantee assumes exactly this sampling.
    """
    dataset = TensorDataset(torch.randn(n, 2), torch.zeros(n, dtype=torch.long))
    # The ordinary loader's batch size only sets the sample rate q = B / N.
    ordinary = DataLoader(dataset, batch_size=int(sample_rate * n))
    private = data_loader.DPDataLoader.from_data_loader(
        ordinary, generator=torch.Generator().manual_seed(seed)
    )
    sizes = [len(xb) for xb, _ in private]
    sampler = uniform_sampler.UniformWithReplacementSampler(
        num_samples=n, sample_rate=sample_rate, generator=torch.Generator().manual_seed(seed + 1)
    )
    sampler_sizes = [len(batch) for batch in sampler]
    mean = n * sample_rate
    return {
        "DPDataLoader batch sizes": sizes,
        "sampler batch sizes": sampler_sizes,
        "batches per epoch": len(sizes),
        "sample_rate": private.sample_rate,
        "mean batch size": sum(sizes) / len(sizes),
        "expected mean (N q)": mean,
        "expected std (sqrt(N q (1 - q)))": (n * sample_rate * (1 - sample_rate)) ** 0.5,
        "empty batches": sizes.count(0),
    }


@demo("BatchMemoryManager: large logical batches in small physical pieces")
def memory_manager(
    logical_batch: int = 200, max_physical: int = 64, epochs: int = 1, seed: int = 0
) -> dict[str, Any]:
    """Train with logical batches of ~200 while never holding more than 64 per-sample gradients.

    Per-sample gradients cost batch x parameters memory, so the batch DP-SGD
    wants for a good signal-to-noise ratio may not fit. BatchMemoryManager
    wraps the private data loader, splits each logical batch into physical
    ones, and makes the optimizer skip its step (accumulating instead) until
    the last piece. Clipping still happens per example, noise is added once
    per logical batch, and the accountant counts logical steps only.
    """
    d = moon_splits(seed=seed)
    model = mlp(seed)
    engine = new_engine("rdp")
    with quiet():
        model, optimizer, train_loader = engine.make_private(
            module=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.5),
            data_loader=DataLoader(TensorDataset(d["x"], d["y"]), batch_size=logical_batch),
            noise_multiplier=1.0,
            max_grad_norm=1.0,
            noise_generator=torch.Generator().manual_seed(seed),
        )
    physical = []
    with one_thread(), quiet():
        for _ in range(epochs):
            with batch_memory.BatchMemoryManager(
                data_loader=train_loader, max_physical_batch_size=max_physical, optimizer=optimizer
            ) as memory_safe_loader:
                for xb, yb in memory_safe_loader:
                    # optimizer.step() below only really steps after the last
                    # physical piece of a logical batch; the others accumulate.
                    physical.append(len(xb))
                    optimizer.zero_grad()
                    nn.functional.cross_entropy(model(xb), yb).backward()
                    optimizer.step()
    return {
        "physical batch sizes": physical,
        "largest physical batch": max(physical),
        "physical batches": len(physical),
        "optimizer steps counted by the accountant": sum(h[2] for h in engine.accountant.history),
        "logical batches per epoch (N / batch)": len(d["x"]) // logical_batch,
    }
