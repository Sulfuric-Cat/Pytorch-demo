"""Memory formats: NCHW shape, NHWC bytes

From torch-tour core/02, Storage, views, strides and memory layout. Runs on its own; needs torch.

Generated from src/torch_tour/core/t02_memory_layout.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def memory_formats(channels: int = 3, height: int = 2, width: int = 2) -> dict[str, Any]:
    """`channels_last` reorders the storage of an image batch but not its shape.

    Indexing stays `x[n, c, h, w]`; only the strides change, so that the values
    of one pixel's channels sit next to each other. Convolution kernels on many
    backends (cuDNN, oneDNN, XNNPACK) are faster with that layout.
    """
    n = 2
    x = torch.arange(n * channels * height * width, dtype=torch.float32)
    x = x.reshape(n, channels, height, width)
    y = x.to(memory_format=torch.channels_last)

    def storage_order(t: torch.Tensor) -> torch.Tensor:
        # Read the buffer front to back, ignoring the tensor's own strides.
        return torch.as_strided(t, (t.numel(),), (1,), 0)

    # A tensor that holds its own channel index shows which channel each storage slot is.
    channel_of = torch.arange(channels).reshape(1, channels, 1, 1).expand_as(x)
    conv = torch.nn.Conv2d(channels, 4, kernel_size=1)
    volume = torch.zeros(1, 2, 2, 2, 2).to(memory_format=torch.channels_last_3d)
    return {
        "shape (both)": tuple(y.shape),
        "values equal": torch.equal(x, y),
        "stride contiguous_format": x.stride(),
        "stride channels_last": y.stride(),
        "y.is_contiguous()": y.is_contiguous(),
        "y.is_contiguous(memory_format=channels_last)": y.is_contiguous(
            memory_format=torch.channels_last
        ),
        "storage order contiguous_format": storage_order(x)[: channels * 4],
        "storage order channels_last": storage_order(y)[: channels * 4],
        "channel of each slot, contiguous_format": storage_order(
            channel_of.contiguous(memory_format=torch.contiguous_format)
        ),
        "channel of each slot, channels_last": storage_order(
            channel_of.contiguous(memory_format=torch.channels_last)
        ),
        # Operators keep the format of their input, so converting the input (and
        # the model, with model.to(memory_format=...)) once is enough.
        "conv(y) is channels_last": conv(y).is_contiguous(memory_format=torch.channels_last),
        "conv(x) is channels_last": conv(x).is_contiguous(memory_format=torch.channels_last),
        "(y * 2) is channels_last": (y * 2).is_contiguous(memory_format=torch.channels_last),
        # preserve_format is the default of clone and the *_like factories:
        # "use whatever layout the input has".
        "y.clone() stride (preserve_format)": y.clone(memory_format=torch.preserve_format).stride(),
        "y.clone(memory_format=contiguous_format) stride": y.clone(
            memory_format=torch.contiguous_format
        ).stride(),
        # Plain contiguous() means contiguous_format, so it undoes channels_last.
        "y.contiguous() stride": y.contiguous().stride(),
        # 5-D tensors (N, C, D, H, W) have their own channels-last format.
        "channels_last_3d stride of (1, 2, 2, 2, 2)": volume.stride(),
        "type(torch.channels_last)": type(torch.channels_last).__name__,
        "is a torch.memory_format": isinstance(torch.channels_last, torch.memory_format),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(memory_formats())
