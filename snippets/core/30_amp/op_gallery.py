"""Op gallery: which ops autocast changes

From torch-tour core/30, Automatic mixed precision. Runs on its own; needs torch.

Generated from src/torch_tour/core/t30_amp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


def pick_device(prefer: str | None = None) -> torch.device:
    """Best device for a demo.

    `torch.accelerator` is the device-agnostic API: it reports whichever of
    cuda / mps / xpu / mtia this build and machine support, so the same code
    runs everywhere without an if-chain over backends.
    """
    if prefer and prefer != "auto":
        device = torch.device(prefer)
        if device.type != "cpu" and not _device_usable(device.type):
            raise Unavailable(
                f"Device {prefer!r} is not available on this machine.",
                "Choose 'auto' or 'cpu'.",
            )
        return device
    if torch.accelerator.is_available():
        return torch.accelerator.current_accelerator()  # type: ignore[return-value]
    return torch.device("cpu")


def _device_usable(kind: str) -> bool:
    if kind == "cuda":
        return torch.cuda.is_available()
    if kind == "mps":
        return torch.backends.mps.is_available()
    if kind == "xpu":
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    return acc is not None and acc.type == kind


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


def _low_dtype(device: torch.device, dtype: str) -> torch.dtype:
    """The autocast dtype: the device's default, or the one asked for by name."""
    if dtype == "default":
        # float16 for CUDA, XPU and MPS, bfloat16 for CPU.
        return torch.get_autocast_dtype(device.type)
    return {"bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(op_gallery())
