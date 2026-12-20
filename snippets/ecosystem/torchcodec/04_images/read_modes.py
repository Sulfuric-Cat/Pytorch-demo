"""Read modes, output dtypes, rotation and animation

From torch-tour torchcodec/04, Image decoding and encoding. Runs on its own; needs PIL, torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t04_images.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import io
import math
from typing import Any

import PIL.Image as PIL_Image
import torch
import torchcodec.decoders as dec


def test_image(height: int = 96, width: int = 128) -> torch.Tensor:
    """A uint8 RGB image with what codecs find hard: sharp edges, smooth ramps and fine detail."""
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    ramp = x / (width - 1)
    # Smooth color: red on the left fading to blue on the right.
    image = torch.stack([1 - ramp, 0.3 + 0 * ramp, ramp])
    # Fine detail in brightness only: diagonal stripes in the top half,
    # a hard-edged checkerboard in the bottom half.
    stripes = 0.5 + 0.5 * torch.sin(2 * math.pi * (x + y) / 6)
    checker = ((x // 8 + y // 8) % 2).float()
    brightness = torch.where(y < height // 2, 0.55 + 0.45 * stripes, 0.4 + 0.6 * checker)
    image = image * brightness
    # A sharp color edge: a yellow disk.
    disk = (x - width * 0.7) ** 2 + (y - height * 0.5) ** 2 < (height * 0.22) ** 2
    image[:, disk] = torch.tensor([1.0, 0.9, 0.1]).unsqueeze(1)
    return (255 * image).round().clamp(0, 255).to(torch.uint8)


def _pil_bytes(image: torch.Tensor, fmt: str, **options: Any) -> bytes:
    """Encode a (C, H, W) uint8 tensor with Pillow, for formats torchcodec cannot write."""
    mode = {1: "L", 3: "RGB", 4: "RGBA"}[image.shape[0]]
    array = image.permute(1, 2, 0).numpy() if image.shape[0] > 1 else image[0].numpy()
    buffer = io.BytesIO()
    PIL_Image.fromarray(array, mode).save(buffer, format=fmt, **options)
    return buffer.getvalue()


def read_modes() -> dict[str, Any]:
    """What `mode=` and `output_dtype=` do, on files with alpha, 16 bits, EXIF and frames.

    The mode converts channels while decoding (GRAY averages color with
    luma weights, *_ALPHA adds an opaque alpha channel when there is none).
    `output_dtype="auto"` keeps 16-bit PNGs as uint16 instead of rounding
    them to 8 bits.
    """
    rgba = torch.cat([test_image(48, 64), torch.zeros(1, 48, 64, dtype=torch.uint8)])
    rgba[3, :, 32:] = 255  # right half opaque, left half transparent
    with_alpha = _pil_bytes(rgba, "PNG")
    modes = {}
    for mode in (
        dec.ImageReadMode.UNCHANGED,
        dec.ImageReadMode.GRAY,
        dec.ImageReadMode.GRAY_ALPHA,
        dec.ImageReadMode.RGB,
        dec.ImageReadMode.RGB_ALPHA,
    ):
        modes[mode.name] = tuple(dec.decode_png(with_alpha, mode=mode).shape)
    # Strings work too, and RGBA is another name for RGB_ALPHA.
    modes['mode="RGB" (string)'] = tuple(dec.decode_image(with_alpha, mode="RGB").shape)
    modes["RGBA is RGB_ALPHA"] = dec.ImageReadMode.RGBA is dec.ImageReadMode.RGB_ALPHA

    # A 16-bit grayscale PNG (Pillow mode I;16).
    ramp = (torch.arange(64 * 48).reshape(48, 64) * 21).to(torch.int32)
    buffer = io.BytesIO()
    PIL_Image.fromarray(ramp.numpy().astype("uint16")).save(buffer, format="PNG")
    deep = buffer.getvalue()
    dtypes = {}
    for dtype in (torch.uint8, torch.uint16, "auto"):
        out = dec.decode_png(deep, mode="UNCHANGED", output_dtype=dtype)
        # uint16 tensors support few ops; widen before reading values.
        wide = out.to(torch.int32)
        dtypes[f"output_dtype={dtype}"] = f"{out.dtype}, max {int(wide.max())}"
    dtypes["16-bit file metadata.bit_depth"] = dec.get_image_metadata(deep).bit_depth

    photo = _exif_jpeg()
    rotated_meta = dec.get_image_metadata(photo)

    frames = [PIL_Image.new("RGB", (24, 24), (60 * i, 120, 255 - 60 * i)) for i in range(4)]
    buffer = io.BytesIO()
    frames[0].save(buffer, format="GIF", save_all=True, append_images=frames[1:], duration=100)
    animated = buffer.getvalue()
    return {
        "modes": modes,
        "dtypes": dtypes,
        "rotation": {
            "stored size (w x h)": "40 x 20",
            "metadata width x height": f"{rotated_meta.width} x {rotated_meta.height}",
            "metadata.rotation": rotated_meta.rotation,
            # The decoder applies the rotation, so the tensor is upright.
            "decoded shape (C, H, W)": tuple(dec.decode_jpeg(photo).shape),
        },
        "animation": {
            "metadata.num_frames": dec.get_image_metadata(animated).num_frames,
            "decode_gif shape (N, C, H, W)": tuple(dec.decode_gif(animated).shape),
        },
        "gray": dec.decode_png(with_alpha, mode="GRAY"),
        "alpha": dec.decode_png(with_alpha, mode="RGB_ALPHA")[3:],
    }


def _exif_jpeg() -> bytes:
    """A 40 x 20 JPEG whose EXIF orientation tag asks for a 90 degree rotation."""
    # EXIF orientation 6 means "rotate 90 degrees clockwise to display".
    photo = PIL_Image.new("RGB", (40, 20), (230, 60, 30))
    exif = photo.getexif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    photo.save(buffer, format="JPEG", exif=exif)
    return buffer.getvalue()


if __name__ == "__main__":
    from pprint import pprint

    pprint(read_modes())
