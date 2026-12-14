"""core/30 · Automatic mixed precision.

Half-size floating point types (bfloat16, float16) halve the memory of every
activation and run matrix multiplications several times faster on hardware
built for them, but they lose digits and, for float16, range. Autocast picks
the precision per operation: matrix products in the low type, numerically
touchy ones (losses, reductions, exponentials) in float32. Gradient scaling
keeps small float16 gradients from rounding to zero.

Docs: https://docs.pytorch.org/docs/2.15/amp.html
      https://docs.pytorch.org/docs/2.15/notes/amp_examples.html
      https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html
"""

from __future__ import annotations

import contextlib
import functools
import math
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from torch_tour import data, training
from torch_tour.env import pick_device, require
from torch_tour.registry import Api, Topic, demo

_SCALER = "torch.amp.GradScaler"
_SCALER_METHODS = (
    "scale",
    "unscale_",
    "step",
    "update",
    "get_scale",
    "get_growth_factor",
    "get_backoff_factor",
    "get_growth_interval",
    "is_enabled",
    "state_dict",
    "load_state_dict",
)

TOPIC = Topic(
    id="core/30",
    title="Automatic mixed precision",
    summary=(
        "torch.amp.autocast on CPU with bfloat16 (and float16): which ops run in the low "
        "precision and which stay float32, measured op by op and layer by layer next to the "
        "official op reference; nesting, threads, the weight cache and custom autograd "
        "Functions; float16 underflow shown numerically and fixed with GradScaler; and "
        "float32 versus autocast training side by side."
    ),
    apis=(
        Api("torch.autocast"),
        # The same class under the name the amp docs page gives it.
        Api("torch.amp.autocast_mode.autocast"),
        Api("torch.amp.autocast_mode.is_autocast_available"),
        Api("torch.amp.custom_fwd"),
        Api("torch.amp.custom_bwd"),
        Api(_SCALER),
        *(Api(f"{_SCALER}.{name}") for name in _SCALER_METHODS),
        Api("torch.is_autocast_enabled"),
        Api("torch.get_autocast_dtype"),
        Api("torch.set_autocast_enabled"),
        Api("torch.set_autocast_dtype"),
        Api("torch.is_autocast_cache_enabled"),
        Api("torch.set_autocast_cache_enabled"),
        Api("torch.clear_autocast_cache"),
        Api("torch.autocast_increment_nesting"),
        Api("torch.autocast_decrement_nesting"),
        Api("torch.finfo"),
        Api("torch.Tensor.element_size"),
        Api("torch.nn.utils.clip_grad_norm_"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/amp.html",
        "https://docs.pytorch.org/docs/2.15/notes/amp_examples.html",
        "https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html",
    ),
)

# ---------------------------------------------------------------------------
# The "Autocast Op Reference" of the docs, copied as data (torch 2.15). Ops not
# in any list are not autocast: they run in the dtype of their inputs.
# ---------------------------------------------------------------------------

_CUDA_LOW = (
    "__matmul__ addbmm addmm addmv addr baddbmm bmm chain_matmul multi_dot conv1d conv2d "
    "conv3d conv_transpose1d conv_transpose2d conv_transpose3d GRUCell linear LSTMCell "
    "matmul mm mv prelu RNNCell"
)
_CUDA_FLOAT32 = (
    "__pow__ __rdiv__ __rpow__ __rtruediv__ acos asin binary_cross_entropy_with_logits cosh "
    "cosine_embedding_loss cdist cosine_similarity cross_entropy cumprod cumsum dist erfinv "
    "exp expm1 group_norm hinge_embedding_loss kl_div l1_loss layer_norm log log_softmax "
    "log10 log1p log2 margin_ranking_loss mse_loss multilabel_margin_loss multi_margin_loss "
    "nll_loss norm normalize pdist poisson_nll_loss pow prod reciprocal rsqrt sinh "
    "smooth_l1_loss soft_margin_loss softmax softmin softplus sum renorm tan "
    "triplet_margin_loss"
)
_CUDA_PROMOTE = (
    "addcdiv addcmul atan2 bilinear cross dot grid_sample index_put scatter_add tensordot"
)
_XPU_LOW = (
    "addbmm addmm addmv addr baddbmm bmm chain_matmul multi_dot conv1d conv2d conv3d "
    "conv_transpose1d conv_transpose2d conv_transpose3d GRUCell linear LSTMCell matmul mm mv "
    "RNNCell"
)
_XPU_FLOAT32 = (
    "__pow__ __rdiv__ __rpow__ __rtruediv__ binary_cross_entropy_with_logits "
    "cosine_embedding_loss cosine_similarity cumsum dist exp group_norm hinge_embedding_loss "
    "kl_div l1_loss layer_norm log log_softmax margin_ranking_loss nll_loss normalize "
    "poisson_nll_loss pow reciprocal rsqrt soft_margin_loss softmax softmin sum "
    "triplet_margin_loss"
)
_XPU_PROMOTE = "bilinear cross grid_sample index_put scatter_add tensordot"
_CPU_LOW = (
    "conv1d conv2d conv3d bmm mm linalg_vecdot baddbmm addmm addbmm linear matmul _convolution "
    "conv_tbc mkldnn_rnn_layer conv_transpose1d conv_transpose2d conv_transpose3d prelu "
    "scaled_dot_product_attention _native_multi_head_attention"
)
_CPU_FLOAT32 = (
    "avg_pool3d binary_cross_entropy grid_sampler grid_sampler_2d _grid_sampler_2d_cpu_fallback "
    "grid_sampler_3d polar prod quantile nanquantile stft cdist trace view_as_complex "
    "cholesky_inverse cholesky_solve inverse lu_solve orgqr ormqr pinverse max_pool3d "
    "max_unpool2d max_unpool3d adaptive_avg_pool3d reflection_pad1d reflection_pad2d "
    "replication_pad1d replication_pad2d replication_pad3d mse_loss cosine_embedding_loss "
    "nll_loss nll_loss2d hinge_embedding_loss poisson_nll_loss cross_entropy_loss l1_loss "
    "huber_loss margin_ranking_loss soft_margin_loss triplet_margin_loss multi_margin_loss "
    "ctc_loss kl_div multilabel_margin_loss binary_cross_entropy_with_logits fft_fft fft_ifft "
    "fft_fft2 fft_ifft2 fft_fftn fft_ifftn fft_rfft fft_irfft fft_rfft2 fft_irfft2 fft_rfftn "
    "fft_irfftn fft_hfft fft_ihfft linalg_cond linalg_matrix_rank linalg_solve linalg_cholesky "
    "linalg_svdvals linalg_eigvals linalg_eigvalsh linalg_inv linalg_householder_product "
    "linalg_tensorinv linalg_tensorsolve fake_quantize_per_tensor_affine geqrf _lu_with_info "
    "svd triangular_solve fractional_max_pool2d fractional_max_pool3d adaptive_max_pool3d "
    "multilabel_margin_loss_forward linalg_qr linalg_cholesky_ex linalg_svd linalg_eig "
    "linalg_eigh linalg_lstsq linalg_inv_ex"
)
_CPU_PROMOTE = "cat stack index_copy"

OP_REFERENCE: dict[str, dict[str, tuple[str, ...]]] = {
    "cuda": {
        "float16": tuple(_CUDA_LOW.split()),
        "float32": tuple(_CUDA_FLOAT32.split()),
        "promote": tuple(_CUDA_PROMOTE.split()),
    },
    # The docs label the XPU lists experimental.
    "xpu": {
        "float16": tuple(_XPU_LOW.split()),
        "float32": tuple(_XPU_FLOAT32.split()),
        "promote": tuple(_XPU_PROMOTE.split()),
    },
    # "float16 shares the lists of bfloat16" on CPU.
    "cpu": {
        "bfloat16": tuple(_CPU_LOW.split()),
        "float32": tuple(_CPU_FLOAT32.split()),
        "promote": tuple(_CPU_PROMOTE.split()),
    },
}


@contextlib.contextmanager
def _one_thread() -> Iterator[None]:
    """Run the enclosed small-model code on a single thread, then restore the count.

    For tensors this small, handing work to the thread pool costs more than the
    arithmetic, and on a busy machine those hand-offs can stall for seconds.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _one_thread_per_step(fn: Callable[..., Iterator[Any]]) -> Callable[..., Iterator[Any]]:
    """Make a training generator compute each step inside `_one_thread`.

    The count is restored before every `yield`, so code that consumes the
    records never sees the changed setting.
    """

    @functools.wraps(fn)
    def stepwise(*args: Any, **kwargs: Any) -> Iterator[Any]:
        steps = fn(*args, **kwargs)
        while True:
            with _one_thread():
                record = next(steps, None)
            if record is None:
                return
            yield record

    return stepwise


def _low_dtype(device: torch.device, dtype: str) -> torch.dtype:
    """The autocast dtype: the device's default, or the one asked for by name."""
    if dtype == "default":
        # float16 for CUDA, XPU and MPS, bfloat16 for CPU.
        return torch.get_autocast_dtype(device.type)
    return {"bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


@demo("Where autocast is on, and with which dtype")
def autocast_state() -> dict[str, Any]:
    """The queries that tell code whether it is inside an autocast region.

    autocast is a context manager (and decorator) whose state is per device
    type and per thread. These queries let library code adapt to it.
    """
    out: dict[str, Any] = {}
    # "Available" means autocast supports the device type, not that this
    # machine has such a device: it is True for "cuda" on a CPU-only build.
    for kind in ("cpu", "cuda", "xpu", "mps", "meta"):
        out[f"is_autocast_available({kind!r})"] = torch.amp.is_autocast_available(kind)
    for kind in ("cpu", "cuda"):
        out[f"get_autocast_dtype({kind!r}) outside"] = _name(torch.get_autocast_dtype(kind))
    out["is_autocast_enabled('cpu') outside"] = torch.is_autocast_enabled("cpu")

    with torch.autocast("cpu", dtype=torch.bfloat16):
        out["is_autocast_enabled('cpu') inside"] = torch.is_autocast_enabled("cpu")
        # Without an argument the query is about CUDA, kept for old code:
        # inside a CPU region it still says False.
        out["is_autocast_enabled() inside a CPU region"] = torch.is_autocast_enabled()
        out["is_autocast_cache_enabled() inside"] = torch.is_autocast_cache_enabled()
        with torch.autocast("cpu", enabled=False):
            out["nested enabled=False: is_autocast_enabled('cpu')"] = torch.is_autocast_enabled(
                "cpu"
            )
        out["back in the outer region"] = torch.is_autocast_enabled("cpu")

        # The state is thread-local: a thread started inside the region does
        # not inherit it (this is why DataParallel replicas need their own).
        seen: dict[str, bool] = {}
        worker = threading.Thread(target=lambda: seen.update(on=torch.is_autocast_enabled("cpu")))
        worker.start()
        worker.join()
        out["is_autocast_enabled('cpu') in a new thread"] = seen["on"]

    # An unsupported dtype does not raise: autocast warns and switches itself off.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.autocast("cpu", dtype=torch.float64):
            out["dtype=float64 requested: enabled"] = torch.is_autocast_enabled("cpu")
    out["warning"] = str(caught[0].message).splitlines()[0] if caught else ""
    return out


@demo("What the context manager does, by hand")
def under_the_hood() -> dict[str, Any]:
    """`torch.autocast.__enter__` and `__exit__` written out with the low-level setters.

    Seeing the steps explains the behaviour: entering saves and sets four
    pieces of thread-local state and counts the nesting depth; leaving the
    outermost region empties the cache of casted weights. Use the context
    manager in real code: it also restores everything when an error escapes.
    """
    a = torch.randn(4, 4, generator=torch.Generator().manual_seed(0))
    saved = (
        torch.is_autocast_enabled("cpu"),
        torch.get_autocast_dtype("cpu"),
        torch.is_autocast_cache_enabled(),
    )
    steps: list[dict[str, Any]] = []
    # --- __enter__ ---
    torch.set_autocast_enabled("cpu", True)
    torch.set_autocast_dtype("cpu", torch.bfloat16)
    depth = torch.autocast_increment_nesting()
    torch.set_autocast_cache_enabled(True)
    try:
        steps.append(
            {
                "where": "after the four setters",
                "nesting depth": depth,
                "mm output dtype": _name((a @ a).dtype),
            }
        )
    finally:
        # --- __exit__ ---
        depth = torch.autocast_decrement_nesting()
        if depth == 0:
            # Only the outermost exit drops the cached low-precision weights.
            torch.clear_autocast_cache()
        torch.set_autocast_enabled("cpu", saved[0])
        torch.set_autocast_dtype("cpu", saved[1])
        torch.set_autocast_cache_enabled(saved[2])
    steps.append(
        {
            "where": "after restoring",
            "nesting depth": depth,
            "mm output dtype": _name((a @ a).dtype),
        }
    )
    return {
        "steps": steps,
        "state restored": (
            torch.is_autocast_enabled("cpu"),
            torch.get_autocast_dtype("cpu"),
            torch.is_autocast_cache_enabled(),
        )
        == saved,
    }


def _gallery_inputs(dtype: torch.dtype, device: torch.device, low_a: torch.dtype | None = None):
    """Small inputs for every op of the gallery, all of `dtype`.

    `low_a` gives only the first matrix another dtype, for mixed-input tests.
    """
    g = torch.Generator().manual_seed(0)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g).to(device=device, dtype=dtype)

    t = {
        "a": rand(8, 8),
        "b": rand(8, 8),
        "v": rand(8),
        "img": rand(1, 2, 8, 8),
        "w": rand(2, 2, 3, 3),
        "vol": rand(1, 2, 4, 4, 4),
        "target": torch.randint(0, 8, (8,), generator=g).to(device),
    }
    t["prob"] = t["b"].sigmoid()
    if low_a is not None:
        t["a"] = t["a"].to(low_a)
    return t


# name -> (names this op has in the docs lists, the call). The call gets the
# input dict; its first tensor argument is always "a" or derived from it.
_GALLERY: dict[str, tuple[tuple[str, ...], Callable[[dict], torch.Tensor]]] = {
    "mm": (("mm",), lambda t: torch.mm(t["a"], t["b"])),
    "a @ b": (("matmul", "__matmul__"), lambda t: t["a"] @ t["b"]),
    "addmm": (("addmm",), lambda t: torch.addmm(t["b"], t["a"], t["b"])),
    "bmm": (("bmm",), lambda t: torch.bmm(t["a"][None], t["b"][None])),
    "linear": (("linear",), lambda t: F.linear(t["a"], t["b"])),
    "conv2d": (("conv2d",), lambda t: F.conv2d(t["a"].reshape(1, 2, 4, 8), t["w"])),
    "conv_transpose2d": (
        ("conv_transpose2d",),
        lambda t: F.conv_transpose2d(t["a"].reshape(1, 2, 4, 8), t["w"]),
    ),
    "scaled_dot_product_attention": (
        ("scaled_dot_product_attention",),
        lambda t: F.scaled_dot_product_attention(t["a"][None], t["b"][None], t["b"][None]),
    ),
    "mv": (("mv",), lambda t: torch.mv(t["a"], t["v"])),
    "relu": ((), lambda t: F.relu(t["a"])),
    "gelu": ((), lambda t: F.gelu(t["a"])),
    "a + b": ((), lambda t: t["a"] + t["b"]),
    "exp": (("exp",), lambda t: t["a"].exp()),
    "softmax": (("softmax",), lambda t: t["a"].softmax(dim=-1)),
    "log_softmax": (("log_softmax",), lambda t: t["a"].log_softmax(dim=-1)),
    "sum": (("sum",), lambda t: t["a"].sum()),
    "cumsum": (("cumsum",), lambda t: t["a"].cumsum(dim=0)),
    "pow": (("pow", "__pow__"), lambda t: t["a"].pow(2)),
    "layer_norm": (("layer_norm",), lambda t: F.layer_norm(t["a"], (8,))),
    "group_norm": (("group_norm",), lambda t: F.group_norm(t["a"].reshape(1, 2, 4, 8), 1)),
    "batch_norm": ((), lambda t: F.batch_norm(t["a"], None, None, training=True)),
    "max_pool2d": ((), lambda t: F.max_pool2d(t["a"].reshape(1, 2, 4, 8), 2)),
    "max_pool3d": (("max_pool3d",), lambda t: F.max_pool3d(t["a"].reshape(1, 2, 2, 4, 4), 2)),
    "cross_entropy": (
        ("cross_entropy", "cross_entropy_loss"),
        lambda t: F.cross_entropy(t["a"], t["target"]),
    ),
    "mse_loss": (("mse_loss",), lambda t: F.mse_loss(t["a"], t["b"])),
    "binary_cross_entropy_with_logits": (
        ("binary_cross_entropy_with_logits",),
        lambda t: F.binary_cross_entropy_with_logits(t["a"], t["prob"]),
    ),
    "binary_cross_entropy": (
        ("binary_cross_entropy",),
        lambda t: F.binary_cross_entropy(t["a"].sigmoid(), t["prob"]),
    ),
    "prod": (("prod",), lambda t: t["a"].prod()),
    "cdist": (("cdist",), lambda t: torch.cdist(t["a"], t["b"])),
    "inverse": (
        ("inverse",),
        lambda t: torch.inverse(t["a"] + 8 * torch.eye(8, device=t["a"].device)),
    ),
    "cat": (("cat",), lambda t: torch.cat([t["a"], t["b"]])),
    "stack": (("stack",), lambda t: torch.stack([t["a"], t["b"]])),
    "index_copy": (
        ("index_copy",),
        lambda t: t["a"].index_copy(0, torch.tensor([0], device=t["a"].device), t["b"][:1]),
    ),
    "addcmul": (("addcmul",), lambda t: torch.addcmul(t["a"], t["b"], t["b"])),
    "dot": (("dot",), lambda t: torch.dot(t["a"][0], t["b"][0])),
}


def _out_dtype(op: Callable[[dict], torch.Tensor], inputs: dict, autocast: Any) -> str:
    try:
        with autocast:
            return _name(op(inputs).dtype)
    except RuntimeError as err:
        # Mixed dtypes that an op does not promote by itself raise here.
        return "error: " + str(err).splitlines()[0][:60]


@demo("Op gallery: which ops autocast changes")
def op_gallery(device: str = "auto", dtype: str = "default") -> dict[str, Any]:
    """Run each op on float32 inputs, low-precision inputs and mixed inputs, and read the dtype.

    The result sorts every op into the three lists of the docs' op reference,
    measured rather than copied: ops that autocast to the low dtype (matrix
    products, convolutions), ops that autocast to float32 (losses and other
    ops that need range or accuracy), and ops that promote mixed inputs to the
    widest type. Everything else runs in whatever dtype its inputs have.
    """
    dev = pick_device(device)
    low = _low_dtype(dev, dtype)
    reference = OP_REFERENCE.get(dev.type, {})
    on = functools.partial(torch.autocast, dev.type, dtype=low)
    rows = []
    for name, (aliases, op) in _GALLERY.items():
        f32 = _out_dtype(op, _gallery_inputs(torch.float32, dev), on())
        lowered = _out_dtype(op, _gallery_inputs(low, dev), on())
        mixed_on = _out_dtype(op, _gallery_inputs(torch.float32, dev, low_a=low), on())
        mixed_off = _out_dtype(
            op, _gallery_inputs(torch.float32, dev, low_a=low), on(enabled=False)
        )
        if f32 == _name(low):
            measured = "autocasts to " + _name(low)
        elif lowered == "float32":
            measured = "autocasts to float32"
        elif mixed_on == "float32" and mixed_off.startswith("error"):
            # Outside autocast this op insists on equal dtypes; inside, autocast
            # casts all inputs to the widest one first.
            measured = "promotes to the widest input"
        elif mixed_on == "float32":
            # cat, stack and a + b promote mixed inputs by themselves, so
            # autocast's promotion cannot be told apart from theirs.
            measured = "keeps the input dtype; mixed inputs give float32"
        else:
            measured = "not autocast: keeps the input dtype"
        listed = [
            ("autocasts to float32" if key == "float32" else "promotes to the widest input")
            if key in ("float32", "promote")
            else "autocasts to " + _name(low)
            for key, names in reference.items()
            if any(alias in names for alias in aliases)
        ]
        docs = listed[0] if listed else "not listed"
        if docs == "not listed":
            agrees = measured.startswith(("not autocast", "keeps"))
        elif docs.startswith("promotes"):
            agrees = mixed_on == "float32" and f32 == "float32" and lowered == _name(low)
        else:
            agrees = measured == docs
        rows.append(
            {
                "op": name,
                "float32 in": f32,
                f"{_name(low)} in": lowered,
                f"mixed in ({_name(low)} + float32)": mixed_on,
                "mixed in, autocast off": mixed_off,
                "measured": measured,
                "docs list": docs,
                "agrees": agrees,
            }
        )
    return {"device": str(dev), "autocast dtype": _name(low), "rows": rows}


@demo("The op reference of the docs, per device")
def op_reference(device_type: str = "cpu") -> dict[str, Any]:
    """The three lists of the docs' "Autocast Op Reference" for one device type.

    CUDA and XPU autocast to float16 by default, CPU to bfloat16; on CPU,
    float16 uses the same lists. The CPU float32 list is mostly linear algebra,
    FFTs and losses; CUDA also keeps softmax, exp, log, sum and the norms in
    float32, because float16 has far less range than bfloat16.
    """
    lists = OP_REFERENCE[device_type]
    return {
        "device type": device_type,
        **{f"{key} ({len(names)} ops)": ", ".join(names) for key, names in lists.items()},
        "in the CUDA float32 list but not in the CPU one": ", ".join(
            sorted(
                set(OP_REFERENCE["cuda"]["float32"])
                # The CPU list names the same op cross_entropy_loss.
                - {name.removesuffix("_loss") for name in OP_REFERENCE["cpu"]["float32"]}
                - set(OP_REFERENCE["cpu"]["float32"])
            )
        ),
    }


class InFloat32(nn.Module):
    """Run the wrapped module in float32 even inside an autocast region.

    The usual way to protect a numerically sensitive part of a model: switch
    autocast off locally and cast the incoming tensor up by hand.
    """

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            return self.module(x.float())


class _TraceNet(nn.Module):
    """A small image classifier with the usual layer types, each a module of its own."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, padding=1)
        self.norm = nn.BatchNorm2d(8)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(8 * 8 * 8, 32)
        # Wrapped so that it runs in float32 whatever autocast says.
        self.layer_norm = InFloat32(nn.LayerNorm(32))
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(32, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.norm(self.conv(x))))
        return self.fc2(self.gelu(self.layer_norm(self.fc1(self.flatten(x)))))


@demo("Tracing dtypes through a model")
def trace_model(dtype: str = "bfloat16", batch: int = 16) -> dict[str, Any]:
    """Run one forward and backward pass under CPU autocast and record every dtype.

    Forward hooks report each layer's output dtype. Unlisted layers (ReLU,
    pooling, BatchNorm on CPU) keep whatever dtype arrives, so once a
    convolution has produced bfloat16, much of the network stays in it. The
    LayerNorm is wrapped in `InFloat32`, a region with autocast switched off,
    so it and the GELU after it run in float32 until the next Linear casts
    down again. The parameters and their gradients stay float32: autocast
    casts copies.
    """
    low = _low_dtype(torch.device("cpu"), dtype)
    torch.manual_seed(0)
    model = _TraceNet()
    x, y = data.shapes_images(batch, seed=0)
    rows: list[dict[str, Any]] = []

    def record(name: str) -> Callable[[nn.Module, tuple, torch.Tensor], None]:
        def hook(module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
            rows.append(
                {
                    "layer": name,
                    "type": type(module).__name__,
                    "input dtype": _name(inputs[0].dtype),
                    "output dtype": _name(output.dtype),
                    "output bytes": output.numel() * output.element_size(),
                    "bytes in float32": output.numel() * 4,
                }
            )

        return hook

    handles = [m.register_forward_hook(record(n)) for n, m in model.named_children()]
    try:
        with torch.autocast("cpu", dtype=low):
            logits = model(x)
            # The loss belongs inside the region: cross_entropy is on the
            # float32 list and returns float32 from low-precision logits.
            loss = F.cross_entropy(logits, y)
    finally:
        for handle in handles:
            handle.remove()
    # backward() outside the region, as the docs recommend: each backward op
    # runs in the dtype its forward op used anyway.
    loss.backward()
    activation = sum(r["output bytes"] for r in rows)
    full = sum(r["bytes in float32"] for r in rows)
    return {
        "rows": rows,
        "loss dtype": _name(loss.dtype),
        "parameter dtypes": sorted({_name(p.dtype) for p in model.parameters()}),
        "gradient dtypes": sorted({_name(p.grad.dtype) for p in model.parameters()}),
        "activation bytes, float32": full,
        f"activation bytes, autocast {_name(low)}": activation,
        "ratio": activation / full,
    }


@demo("Nesting: switching autocast off for a region")
def nesting() -> dict[str, Any]:
    """A region with `enabled=False` inside an autocast region runs in the dtypes it is given.

    Inside such a region the ops no longer cast, so low-precision tensors from
    the surrounding region must be cast back by hand before they meet float32
    ones. Re-entering autocast needs no manual casts.
    """
    g = torch.Generator().manual_seed(0)
    a, b, c, d = (torch.randn(8, 8, generator=g) for _ in range(4))
    out: dict[str, Any] = {}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        e = torch.mm(a, b)
        out["e = mm(a, b) in the region"] = _name(e.dtype)
        with torch.autocast("cpu", enabled=False):
            try:
                torch.mm(c, e)
                out["mm(c, e) with autocast off"] = "worked"
            except RuntimeError as err:
                out["mm(c, e) with autocast off"] = "error: " + str(err).splitlines()[0]
            f = torch.mm(c, e.float())
            out["mm(c, e.float()) with autocast off"] = _name(f.dtype)
        g16 = torch.mm(d, f)
        out["mm(d, f) back in the region"] = _name(g16.dtype)

    # As a decorator, for example on a model's forward method.
    @torch.autocast("cpu", dtype=torch.bfloat16)
    def forward(x: torch.Tensor) -> torch.Tensor:
        return x @ b

    out["@torch.autocast decorated function returns"] = _name(forward(a).dtype)
    out["after it returned, autocast is"] = "on" if torch.is_autocast_enabled("cpu") else "off"
    return out


def _count_casts(outputs: list[torch.Tensor]) -> int:
    """Distinct dtype conversions recorded in the autograd graph behind `outputs`."""
    found: dict[int, Any] = {}
    stack = [out.grad_fn for out in outputs]
    while stack:
        node = stack.pop()
        if node is None:
            continue
        # A conversion autocast makes of a tensor that requires grad is
        # recorded like any other op, as a ToCopyBackward0 node.
        if type(node).__name__ == "ToCopyBackward0":
            found[id(node)] = node
        stack.extend(parent for parent, _ in node.next_functions)
    return len(found)


@demo("The weight cache (cache_enabled)")
def weight_cache(calls: int = 3) -> dict[str, Any]:
    """Count the weight conversions when one layer is called several times in a region.

    Autocast keeps the low-precision copy of each leaf tensor that requires
    grad (the parameters) until the outermost region ends, so a layer applied
    `calls` times converts its weight and bias once. With
    `cache_enabled=False` they are converted on every call. The conversions
    are counted in the autograd graph, where every one of them is a node.
    """
    torch.manual_seed(0)
    layer = nn.Linear(16, 16)
    x = torch.randn(4, 16)
    out: dict[str, Any] = {"calls": calls}
    for cache in (True, False):
        with torch.autocast("cpu", cache_enabled=cache):
            outputs = [layer(x) for _ in range(calls)]
        out[f"weight and bias conversions, cache_enabled={cache}"] = _count_casts(outputs)
    # The input is converted on every call either way; it does not require
    # grad, so those conversions leave no node in the graph.
    return out


class _ScaledMatmul(torch.autograd.Function):
    """x @ w, written as a custom Function, that records the autocast state it sees."""

    seen: ClassVar[dict[str, Any]] = {}

    @staticmethod
    @torch.amp.custom_fwd(device_type="cpu", cast_inputs=torch.float32)
    def forward(ctx, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        _ScaledMatmul.seen["forward: input dtypes"] = (_name(x.dtype), _name(w.dtype))
        _ScaledMatmul.seen["forward: autocast enabled"] = torch.is_autocast_enabled("cpu")
        return x @ w

    @staticmethod
    @torch.amp.custom_bwd(device_type="cpu")
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, w = ctx.saved_tensors
        _ScaledMatmul.seen["backward: autocast enabled"] = torch.is_autocast_enabled("cpu")
        return grad @ w.T, x.T @ grad


class _FollowMatmul(torch.autograd.Function):
    """The same Function without cast_inputs: it follows the surrounding autocast state."""

    seen: ClassVar[dict[str, Any]] = {}

    @staticmethod
    @torch.amp.custom_fwd(device_type="cpu")
    def forward(ctx, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        _FollowMatmul.seen["forward: input dtypes"] = (_name(x.dtype), _name(w.dtype))
        _FollowMatmul.seen["forward: autocast enabled"] = torch.is_autocast_enabled("cpu")
        return x @ w

    @staticmethod
    @torch.amp.custom_bwd(device_type="cpu")
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, w = ctx.saved_tensors
        _FollowMatmul.seen["backward: autocast enabled"] = torch.is_autocast_enabled("cpu")
        # Under autocast this matmul runs in bfloat16 again; the gradients are
        # cast back to each input's dtype by autograd.
        return grad @ w.T, x.T @ grad


@demo("custom_fwd and custom_bwd on a custom autograd Function")
def custom_function() -> dict[str, Any]:
    """Make a custom Function behave predictably inside autocast regions.

    A Function's forward and backward are plain Python, and backward runs
    later, outside the region. `custom_fwd(cast_inputs=torch.float32)` casts
    floating-point inputs and runs forward with autocast off (for code that
    must run in float32); without `cast_inputs` forward sees the region's
    state. `custom_bwd` makes backward run with the state forward ran with.
    """
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 4, generator=g).bfloat16().requires_grad_()
    w = torch.randn(4, 4, generator=g).requires_grad_()
    out: dict[str, Any] = {}
    for label, fn in (("cast_inputs=float32", _ScaledMatmul), ("no cast_inputs", _FollowMatmul)):
        fn.seen.clear()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = fn.apply(x, w)
        y.float().sum().backward()
        out[label] = {**fn.seen, "output dtype": _name(y.dtype)}
    # Outside a region custom_fwd does nothing: bfloat16 inputs are not cast
    # to float32, and the output stays bfloat16.
    outside = _ScaledMatmul.apply(x.detach(), w.detach().bfloat16())
    out["outside a region, cast_inputs=float32: output dtype"] = _name(outside.dtype)
    out["gradient dtypes follow the inputs"] = (_name(x.grad.dtype), _name(w.grad.dtype))
    return out


@demo("float16 range: why small gradients vanish")
def float16_range(scale_power: int = 16) -> dict[str, Any]:
    """Cast magnitudes from 1e-12 to 1e6 to float16 and measure what survives.

    float16 has 5 exponent bits: nothing below about 6e-8 survives (it rounds
    to zero) and nothing above 65504 (it becomes inf). Gradients of real
    networks often lie around 1e-8 to 1e-5. Multiplying by a scale such as
    2**16 before the cast and dividing in float32 afterwards moves them into
    the range. bfloat16 has float32's 8 exponent bits and needs no scaling,
    at the price of fewer significant digits.
    """
    scale = 2.0**scale_power
    exponents = torch.linspace(-12, 6, 181, dtype=torch.float64)
    values = 10.0**exponents

    def error(rounded: torch.Tensor) -> list[float]:
        # Relative error, with "lost" (zero or inf) shown as 1. Values that
        # happen to be exact (powers of two) would have error 0, which a log
        # axis cannot show, so errors below 1e-6 are drawn at 1e-6.
        rel = ((rounded.double() - values) / values).abs()
        lost = (rounded == 0) | rounded.isinf()
        return torch.where(lost, torch.ones_like(rel), rel.clamp(1e-6, 1)).tolist()

    as_half = values.to(torch.float16)
    scaled = (values * scale).to(torch.float16).float() / scale
    as_bf16 = values.to(torch.bfloat16)
    f16, bf16 = torch.finfo(torch.float16), torch.finfo(torch.bfloat16)
    smallest_subnormal = 2.0**-24
    return {
        "log10 magnitude": exponents.tolist(),
        "relative error": {
            "float16": error(as_half),
            f"float16 after scaling by 2**{scale_power}": error(scaled),
            "bfloat16": error(as_bf16),
        },
        "marks": {
            "float16 smallest subnormal": [math.log10(smallest_subnormal)],
            "float16 smallest normal": [math.log10(f16.tiny)],
            "float16 max": [math.log10(f16.max)],
        },
        "float16: max": f16.max,
        "float16: smallest normal (finfo.tiny)": f16.tiny,
        "float16: smallest subnormal (2**-24)": smallest_subnormal,
        "float16: eps": f16.eps,
        "bfloat16: max": bf16.max,
        "bfloat16: smallest normal": bf16.tiny,
        "bfloat16: eps": bf16.eps,
        "1e-8 in float16": float(torch.tensor(1e-8).half()),
        f"1e-8 * 2**{scale_power} in float16, divided back": float(
            (torch.tensor(1e-8) * scale).half().float() / scale
        ),
        "largest magnitude that survives the scaling": f16.max / scale,
    }


@demo("Underflow in a real backward pass, and loss scaling")
def underflow_in_backward(loss_factor: float = 1e-6, scale_power: int = 16) -> dict[str, Any]:
    """A float16 forward pass on the CPU whose small gradients round to zero.

    CPU autocast accepts float16 as well as bfloat16, so the problem GPUs have
    can be reproduced here. The tiny `loss_factor` stands in for a loss whose
    gradients are small. The parameters are float32, but the gradient flowing
    back through the float16 matmuls is float16 and underflows before it is
    cast back. Scaling the loss by 2**16 keeps it representable.
    """
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
    x = torch.randn(64, 32, generator=torch.Generator().manual_seed(1))
    scale = 2.0**scale_power

    def gradients(dtype: torch.dtype | None, factor: float) -> dict[str, torch.Tensor]:
        model.zero_grad()
        with torch.autocast("cpu", dtype=dtype or torch.bfloat16, enabled=dtype is not None):
            loss = model(x).float().pow(2).mean() * loss_factor
        (loss * factor).backward()
        # Dividing by the factor in float32 is what GradScaler.unscale_ does.
        return {name: p.grad / factor for name, p in model.named_parameters()}

    reference = gradients(None, 1.0)
    plain = gradients(torch.float16, 1.0)
    scaled = gradients(torch.float16, scale)
    rows = []
    for name, ref in reference.items():
        rows.append(
            {
                "parameter": name,
                "typical |gradient| (float32)": float(ref.abs().median()),
                "zero in float32": float((ref == 0).float().mean()),
                "zero with float16 autocast": float((plain[name] == 0).float().mean()),
                f"zero with float16 and scale 2**{scale_power}": float(
                    (scaled[name] == 0).float().mean()
                ),
                "median relative error with scaling": float(
                    ((scaled[name] - ref).abs() / ref.abs().clamp(min=1e-30)).median()
                ),
            }
        )
    return {"rows": rows, "gradient dtype": _name(plain["0.weight"].dtype)}


@demo("GradScaler step by step")
def scaler_steps(
    init_scale: float = 1024.0, growth_interval: int = 3, inf_at: int = 4, steps: int = 10
) -> dict[str, Any]:
    """The scale -> backward -> unscale_ -> clip -> step -> update sequence, with its numbers.

    GradScaler multiplies the loss by its scale, so every gradient comes out
    scaled. unscale_ divides them back in place (so clipping sees true values)
    and notes whether any is inf or NaN. step skips the optimizer step if so;
    update halves the scale after a skipped step and doubles it after
    `growth_interval` clean ones. A device type with real float16 training
    needs an accelerator; the bookkeeping itself runs on CPU tensors.
    """
    weight = nn.Parameter(torch.ones(3))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    scaler = torch.amp.GradScaler(
        "cpu",
        init_scale=init_scale,
        growth_factor=2.0,
        backoff_factor=0.5,
        growth_interval=growth_interval,
    )
    rows = []
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        # A fake overflow at step `inf_at`, as a float16 forward pass would
        # produce when the scale is too large.
        bad = float("inf") if step == inf_at else 3.0
        loss = (weight * torch.tensor([1.0, 2.0, bad])).sum()
        scale_used = scaler.get_scale()
        scaler.scale(loss).backward()
        scaled_grad = weight.grad.clone()
        scaler.unscale_(optimizer)
        unscaled_grad = weight.grad.clone()
        # Clip between unscale_ and step: on scaled gradients the threshold
        # would mean something different every time the scale changes.
        norm = float(nn.utils.clip_grad_norm_([weight], max_norm=1.0))
        before = weight.detach().clone()
        scaler.step(optimizer)
        scaler.update()
        rows.append(
            {
                "step": step,
                "scale used": scale_used,
                "scaled grad[0]": float(scaled_grad[0]),
                "unscaled grad[0]": float(unscaled_grad[0]),
                "grad norm": norm,
                "optimizer step skipped": bool(torch.equal(before, weight.detach())),
                "scale after update": scaler.get_scale(),
            }
        )
    state = scaler.state_dict()
    restored = torch.amp.GradScaler("cpu")
    restored.load_state_dict(state)
    disabled = torch.amp.GradScaler("cpu", enabled=False)
    loss = torch.tensor(2.0)
    return {
        "rows": rows,
        "state_dict": state,
        "restored scale": restored.get_scale(),
        "restored growth_interval": restored.get_growth_interval(),
        "growth factor, backoff factor": (scaler.get_growth_factor(), scaler.get_backoff_factor()),
        # enabled=False turns every method into a pass-through, so one training
        # loop serves float32 and float16 runs.
        "disabled scaler: is_enabled()": disabled.is_enabled(),
        "disabled scaler: scale(loss) is loss": disabled.scale(loss) is loss,
    }


def _mlp(width: int, seed: int) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(2, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 3)
    )


@dataclass
class AmpStep:
    """One step of two identical models, one in float32 and one under autocast."""

    step: int
    loss_float32: float
    loss_autocast: float
    accuracy_float32: float
    accuracy_autocast: float
    # Largest difference between the two models' weights so far.
    weight_gap: float
    # Only set by the GradScaler demo.
    scale: float | None = None
    skipped: bool | None = None


@demo("float32 and autocast training side by side", slow=True, fast={"steps": 20})
@_one_thread_per_step
def autocast_training(
    steps: int = 200,
    dtype: str = "bfloat16",
    width: int = 64,
    lr: float = 0.01,
    seed: int = 0,
    writer: SummaryWriter | None = None,
) -> Iterator[AmpStep]:
    """Two copies of one MLP, same data, same order; one runs its forward pass under autocast.

    This is the CPU form of mixed-precision training: no GradScaler, because
    bfloat16 has float32's range. The model, optimizer and gradients stay
    float32; only the forward pass (and the loss) sits inside the region.
    """
    x, y = data.spirals(600, noise=0.2, seed=seed)
    low = _low_dtype(torch.device("cpu"), dtype)
    reference, mixed = _mlp(width, seed), _mlp(width, seed)
    optimizers = [torch.optim.Adam(m.parameters(), lr=lr) for m in (reference, mixed)]
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    batches = training.cycle(loader)
    for step in range(1, steps + 1):
        xb, yb = next(batches)
        results = []
        for model, optimizer, on in (
            (reference, optimizers[0], False),
            (mixed, optimizers[1], True),
        ):
            optimizer.zero_grad()
            with torch.autocast("cpu", dtype=low, enabled=on):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            # Outside the region; gradients arrive in float32 because the
            # parameters are float32.
            loss.backward()
            optimizer.step()
            results.append((float(loss.detach()), training.accuracy(logits.float(), yb)))
        gap = max(
            float((a - b).detach().abs().max())
            for a, b in zip(reference.parameters(), mixed.parameters(), strict=True)
        )
        if writer is not None:
            writer.add_scalars("loss", {"float32": results[0][0], "autocast": results[1][0]}, step)
            writer.add_scalar("weight_gap", gap, step)
        yield AmpStep(step, results[0][0], results[1][0], results[0][1], results[1][1], gap)


def scaler_training_run(
    device: torch.device,
    steps: int = 200,
    width: int = 256,
    lr: float = 0.01,
    clip: float = 1.0,
    seed: int = 0,
    writer: SummaryWriter | None = None,
) -> Iterator[AmpStep]:
    """float16 autocast with GradScaler next to a float32 twin, on any device.

    The demo below runs this on an accelerator. The test suite runs it on the
    CPU, whose autocast also accepts float16, to check the same code path.
    """
    x, y = data.spirals(600, noise=0.2, seed=seed)
    x, y = x.to(device), y.to(device)
    reference, mixed = _mlp(width, seed).to(device), _mlp(width, seed).to(device)
    opt_ref = torch.optim.Adam(reference.parameters(), lr=lr)
    opt_mix = torch.optim.Adam(mixed.parameters(), lr=lr)
    scaler = torch.amp.GradScaler(device.type)
    g = torch.Generator().manual_seed(seed)
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(x), (64,), generator=g).to(device)
        xb, yb = x[idx], y[idx]

        opt_ref.zero_grad()
        ref_logits = reference(xb)
        ref_loss = F.cross_entropy(ref_logits, yb)
        ref_loss.backward()
        nn.utils.clip_grad_norm_(reference.parameters(), clip)
        opt_ref.step()

        opt_mix.zero_grad()
        with torch.autocast(device.type, dtype=torch.float16):
            logits = mixed(xb)
            loss = F.cross_entropy(logits, yb)
        scale = scaler.get_scale()
        # 1. backward on the scaled loss: every gradient comes out x scale.
        scaler.scale(loss).backward()
        # 2. Divide the gradients back, in place, so clipping sees true values.
        scaler.unscale_(opt_mix)
        nn.utils.clip_grad_norm_(mixed.parameters(), clip)
        before = next(mixed.parameters()).detach().clone()
        # 3. Step, unless unscale_ found an inf or NaN.
        scaler.step(opt_mix)
        # 4. Shrink the scale after an overflow, grow it after a clean stretch.
        scaler.update()
        skipped = bool(torch.equal(before, next(mixed.parameters()).detach()))
        gap = max(
            float((a - b).detach().abs().max())
            for a, b in zip(reference.parameters(), mixed.parameters(), strict=True)
        )
        if writer is not None:
            losses = {"float32": float(ref_loss.detach()), "float16": float(loss.detach())}
            writer.add_scalars("loss", losses, step)
            writer.add_scalar("scale", scale, step)
        yield AmpStep(
            step,
            float(ref_loss.detach()),
            float(loss.detach()),
            training.accuracy(ref_logits.detach(), yb),
            training.accuracy(logits.detach().float(), yb),
            gap,
            scale=scale,
            skipped=skipped,
        )


@demo(
    "GradScaler training with float16 on an accelerator",
    slow=True,
    requires=("accelerator",),
    fast={"steps": 20},
)
def gradscaler_training(
    steps: int = 200,
    width: int = 256,
    lr: float = 0.01,
    clip: float = 1.0,
    seed: int = 0,
    writer: SummaryWriter | None = None,
) -> Iterator[AmpStep]:
    """The full float16 recipe: autocast forward, scaled backward, unscale_, clip, step, update.

    float16 is the fast low-precision type of most GPUs, and its narrow range
    is what GradScaler exists for. The float32 twin shows that the result
    matches. On a CPU-only machine this demo is skipped; the
    `autocast_training` demo shows the CPU recipe with bfloat16.
    """
    # Checked here too, not only through `requires=`: a direct call on a
    # CPU-only machine must say why instead of running float16 on the CPU,
    # where it is slow and not what this demo is about.
    require("accelerator")
    yield from scaler_training_run(pick_device(), steps, width, lr, clip, seed, writer)


@demo("float32 versus autocast: accuracy, memory, speed")
def float32_vs_autocast(
    dtype: str = "bfloat16", batch: int = 64, width: int = 512, repeats: int = 3
) -> dict[str, Any]:
    """The same forward pass in float32 and under autocast.

    The outputs agree to about two or three significant digits (bfloat16 keeps
    8 bits of mantissa). Activation memory is computed from the dtypes the
    hooks saw, so it is exact; the times are measured once and only reported,
    because they depend on the CPU (bfloat16 matmuls gain most on CPUs with
    AVX512-BF16 or AMX instructions) and on what else the machine is doing.
    """
    device = pick_device()
    low = _low_dtype(device, dtype)
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(width, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 10)
    ).to(device)
    x = torch.randn(batch, width, generator=torch.Generator().manual_seed(1)).to(device)
    # Bytes of every layer's output, collected by forward hooks: computed from
    # numel and element_size, so the comparison is exact, unlike a timing.
    sizes: dict[str, list[int]] = {"float32": [], "autocast": []}

    def run(enabled: bool) -> tuple[torch.Tensor, float]:
        key = "autocast" if enabled else "float32"
        handles = [
            m.register_forward_hook(
                lambda _m, _i, o, key=key: sizes[key].append(o.numel() * o.element_size())
            )
            for m in model
        ]
        with torch.no_grad(), torch.autocast(device.type, dtype=low, enabled=enabled):
            out = model(x)
            for handle in handles:
                handle.remove()
            # The first call above also served as a warm-up (one-time setup,
            # weight conversion); only the repeats are timed.
            start = time.perf_counter()
            for _ in range(repeats):
                model(x)
            # Accelerators run asynchronously: wait, or the clock stops early.
            if device.type != "cpu":
                torch.accelerator.synchronize()
        return out.float(), (time.perf_counter() - start) / repeats

    reference, t32 = run(False)
    mixed, tlow = run(True)
    return {
        "device": str(device),
        "autocast dtype": _name(low),
        "max |difference| of outputs": float((reference - mixed).abs().max()),
        "max |output|": float(reference.abs().max()),
        "outputs close (rtol 5e-2, atol 5e-2)": bool(
            torch.allclose(reference, mixed, rtol=5e-2, atol=5e-2)
        ),
        "activation bytes, float32": sum(sizes["float32"]),
        "activation bytes, autocast": sum(sizes["autocast"]),
        "activation bytes per layer, autocast / float32": [
            a / b for a, b in zip(sizes["autocast"], sizes["float32"], strict=True)
        ],
        "seconds per forward, float32 (reported only)": t32,
        "seconds per forward, autocast (reported only)": tlow,
        "CPU capability": torch.backends.cpu.get_cpu_capability(),
    }
