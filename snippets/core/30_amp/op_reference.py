"""The op reference of the docs, per device

From torch-tour core/30, Automatic mixed precision. Runs on its own; needs only the standard library.

Generated from src/torch_tour/core/t30_amp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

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


if __name__ == "__main__":
    from pprint import pprint

    pprint(op_reference())
