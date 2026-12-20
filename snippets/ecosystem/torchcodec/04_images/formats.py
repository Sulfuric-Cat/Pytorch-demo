"""Every format through its decoder and through decode_image

From torch-tour torchcodec/04, Image decoding and encoding. Runs on its own; needs PIL, torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t04_images.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import io
import math
from collections.abc import Callable
from typing import Any

import PIL.Image as PIL_Image
import torch
import torchcodec.decoders as dec
import torchcodec.encoders as enc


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


def _error(err: Exception) -> str:
    return str(err).strip().splitlines()[-1][-120:]


def formats() -> dict[str, Any]:
    """Make one file per format, then decode it two ways and read its metadata.

    `decode_image` sniffs the format from the first bytes, so it is the one
    to use when you do not know the format; the specific decoders skip that
    and accept format-specific options (decode_jpeg: batches and devices;
    decode_avif: threads). HEIC needs an HEIC file, and nothing installed
    here can write one; libheif also reads AVIF (both formats use the HEIF
    container), so decode_heic is shown on the AVIF file.
    """
    image = test_image()
    files: dict[str, tuple[Callable[[], bytes], Callable]] = {
        "jpeg": (
            lambda: bytes(enc.JpegEncoder(image).to_tensor(quality=90).numpy()),
            dec.decode_jpeg,
        ),
        "png": (lambda: bytes(enc.PngEncoder(image).to_tensor().numpy()), dec.decode_png),
        "webp (lossless)": (lambda: _pil_bytes(image, "WEBP", lossless=True), dec.decode_webp),
        "gif": (lambda: _pil_bytes(image, "GIF"), dec.decode_gif),
        "avif": (lambda: _pil_bytes(image, "AVIF", quality=90), dec.decode_avif),
        "avif via decode_heic": (lambda: _pil_bytes(image, "AVIF", quality=90), dec.decode_heic),
    }
    rows, decoded = [], {"original": image}
    for name, (make, decoder) in files.items():
        try:
            blob = make()
        except Exception as err:  # Pillow built without this format
            rows.append({"format": name, "error": f"could not create the file: {_error(err)}"})
            continue
        try:
            specific = decoder(blob)
            generic = dec.decode_image(blob)
            meta = dec.get_image_metadata(blob)
        except (RuntimeError, ImportError) as err:
            # The real reason: a torchcodec build without libavif raises
            # RuntimeError; libheif, which torchcodec does not bundle (it is
            # LGPL), raises ImportError when it is not installed.
            rows.append({"format": name, "decoder": decoder.__name__, "error": _error(err)})
            continue
        decoded[name] = specific
        rows.append(
            {
                "format": name,
                "decoder": decoder.__name__,
                "bytes": len(blob),
                "shape": tuple(specific.shape),
                "dtype": str(specific.dtype),
                "same as decode_image": bool(torch.equal(specific, generic)),
                "metadata is an ImageMetadata": isinstance(meta, dec.ImageMetadata),
                "metadata.format": meta.format,
                "num_channels": meta.num_channels,
                "bit_depth": meta.bit_depth,
                "mean abs error (0-255)": round(
                    float((specific.float() - image.float()).abs().mean()), 2
                ),
            }
        )
    try:
        dec.decode_image(b"BM" + bytes(60))
        bmp = "decoded"
    except (RuntimeError, ValueError) as err:
        bmp = str(err).split(". If")[0]
    return {"rows": rows, "images": decoded, "BMP and other formats": bmp}


if __name__ == "__main__":
    from pprint import pprint

    pprint(formats())
