"""torchcodec/04 · Image decoding and encoding.

torchvision.io's image functions are deprecated in torchvision 0.29; their
replacements live in torchcodec. The image decoders use the format libraries
directly (libjpeg-turbo, libpng, libwebp, giflib, libavif, libheif), not FFmpeg,
so this topic runs without FFmpeg. The demos decode every format into a uint8
(C, H, W) tensor, show what the read modes and output dtypes do, and measure
how JPEG quality trades file size for error while PNG compression only trades
size for time.

Docs: https://meta-pytorch.org/torchcodec/stable/api_ref_decoders.html
      https://meta-pytorch.org/torchcodec/stable/api_ref_encoders.html
      https://meta-pytorch.org/torchcodec/stable/generated_examples/decoding/image_decoding.html
"""

from __future__ import annotations

import io
import math
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

dec = optional_import("torchcodec.decoders")
enc = optional_import("torchcodec.encoders")
# Pillow comes with matplotlib. It is used only to create WebP, GIF and AVIF
# test files, because torchcodec has no encoders for those formats.
PIL_Image = optional_import("PIL.Image")

_DOCS = "https://meta-pytorch.org/torchcodec/stable"
_IM = "torchcodec.decoders.ImageMetadata"
_RM = "torchcodec.decoders.ImageReadMode"

TOPIC = Topic(
    id="torchcodec/04",
    title="Image decoding and encoding",
    summary=(
        "decode_image and the per-format decoders (JPEG, PNG, WebP, GIF, AVIF, HEIC), "
        "get_image_metadata, the ImageReadMode channel modes and output dtypes, EXIF rotation, "
        "animated GIFs, batched JPEG decoding, and JpegEncoder and PngEncoder with their "
        "quality and compression settings. No FFmpeg needed."
    ),
    requires=("lib:torchcodec",),
    apis=(
        Api("torchcodec.decoders.decode_image"),
        Api("torchcodec.decoders.decode_jpeg"),
        Api("torchcodec.decoders.decode_png"),
        Api("torchcodec.decoders.decode_webp"),
        Api("torchcodec.decoders.decode_gif"),
        Api("torchcodec.decoders.decode_avif"),
        Api("torchcodec.decoders.decode_heic"),
        Api("torchcodec.decoders.get_image_metadata"),
        Api(_IM),
        Api(f"{_IM}.format"),
        Api(f"{_IM}.width"),
        Api(f"{_IM}.height"),
        Api(f"{_IM}.num_channels"),
        Api(f"{_IM}.bit_depth"),
        Api(f"{_IM}.num_frames"),
        Api(f"{_IM}.rotation"),
        Api(_RM),
        Api(f"{_RM}.UNCHANGED"),
        Api(f"{_RM}.GRAY"),
        Api(f"{_RM}.GRAY_ALPHA"),
        Api(f"{_RM}.RGB"),
        Api(f"{_RM}.RGB_ALPHA"),
        Api(f"{_RM}.RGBA"),
        Api("torchcodec.encoders.JpegEncoder"),
        Api("torchcodec.encoders.JpegEncoder.to_tensor"),
        Api("torchcodec.encoders.JpegEncoder.to_file"),
        Api("torchcodec.encoders.JpegEncoder.to_file_like"),
        Api("torchcodec.encoders.PngEncoder"),
        Api("torchcodec.encoders.PngEncoder.to_tensor"),
        Api("torchcodec.encoders.PngEncoder.to_file"),
        Api("torchcodec.encoders.PngEncoder.to_file_like"),
    ),
    docs=(
        f"{_DOCS}/generated_examples/decoding/image_decoding.html",
        f"{_DOCS}/generated_examples/encoding/image_encoding.html",
        "https://docs.pytorch.org/vision/stable/io.html",
    ),
)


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


@demo("Every format through its decoder and through decode_image")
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


@demo("Read modes, output dtypes, rotation and animation")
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


@demo("JPEG quality and PNG compression level", slow=True, fast={"qualities": "5,50,95"})
def quality_curves(qualities: str = "1,5,10,20,30,50,70,85,95,100") -> dict[str, Any]:
    """JPEG trades size for error; PNG is lossless at every level and trades size for time.

    JPEG throws away high-frequency detail in 8 x 8 blocks and stores color at
    half resolution, which is why its errors appear first on the stripes and
    the edges. PNG's compression_level (0 to 9) only changes how hard zlib
    searches for repeats.
    """
    image = test_image()
    jpeg: dict[str, list] = {"quality": [], "bytes": [], "mean abs error": [], "PSNR (dB)": []}
    crops = {}
    for quality in [int(q) for q in qualities.split(",")]:
        blob = enc.JpegEncoder(image).to_tensor(quality=quality)
        back = dec.decode_jpeg(blob)
        mse = (back.float() - image.float()).pow(2).mean()
        jpeg["quality"].append(quality)
        jpeg["bytes"].append(blob.numel())
        jpeg["mean abs error"].append(round(float((back.float() - image.float()).abs().mean()), 2))
        jpeg["PSNR (dB)"].append(
            round(float(10 * torch.log10(255**2 / mse)), 2) if mse > 0 else math.inf
        )
        # Keep a zoomed crop of the stripes and the disk edge, where errors show first.
        if quality in (5, 30, 95):
            crops[f"quality {quality}"] = back[:, 24:72, 56:104]
    png = []
    # Timings are tiny and noisy for a small image; the size column is the point.
    for level in range(10):
        start = time.perf_counter()
        blob = enc.PngEncoder(image).to_tensor(compression_level=level)
        elapsed = time.perf_counter() - start
        png.append(
            {
                "compression_level": level,
                "bytes": blob.numel(),
                "encode (ms)": round(1000 * elapsed, 2),
                "lossless": bool(torch.equal(dec.decode_png(blob), image)),
            }
        )
    return {
        "jpeg": jpeg,
        "png": png,
        "raw bytes": image.numel(),
        "crops": {"original": image[:, 24:72, 56:104], **crops},
    }


@demo("Batches and destinations")
def batches_and_destinations(batch: int = 8) -> dict[str, Any]:
    """decode_jpeg takes a list and returns a list; encoders write to tensor, file or file-like.

    Passing a list lets the decoder parallelise (on CUDA it uses nvJPEG's
    batched path). Encoders take uint8 (C, H, W) tensors with 1 or 3
    channels only: no alpha and no 16-bit output.
    """
    image = test_image()
    blobs = [enc.JpegEncoder(image.roll(i * 8, dims=2)).to_tensor(quality=80) for i in range(batch)]
    start = time.perf_counter()
    as_list = dec.decode_jpeg(blobs)
    list_ms = 1000 * (time.perf_counter() - start)
    start = time.perf_counter()
    one_by_one = [dec.decode_jpeg(b) for b in blobs]
    loop_ms = 1000 * (time.perf_counter() - start)
    jpeg, png = enc.JpegEncoder(image), enc.PngEncoder(image)
    with tempfile.TemporaryDirectory() as folder:
        jpeg.to_file(Path(folder) / "image.jpg", quality=80)
        png.to_file(Path(folder) / "image.png")
        on_disk = {p.name: p.stat().st_size for p in sorted(Path(folder).iterdir())}
        # File paths decode directly.
        from_path = dec.decode_image(Path(folder) / "image.png")
    jpeg_buffer, png_buffer = io.BytesIO(), io.BytesIO()
    jpeg.to_file_like(jpeg_buffer, quality=80)
    png.to_file_like(png_buffer)
    refusals = {}
    for name, bad in (
        ("4 channels (RGBA)", torch.zeros(4, 8, 8, dtype=torch.uint8)),
        ("float32", torch.zeros(3, 8, 8)),
    ):
        try:
            enc.PngEncoder(bad).to_tensor()
            refusals[name] = "accepted"
        except (RuntimeError, ValueError) as err:
            refusals[name] = _error(err)[-70:]
    return {
        "type returned for a list": type(as_list).__name__,
        "len": len(as_list),
        "list equals one by one": all(
            torch.equal(a, b) for a, b in zip(as_list, one_by_one, strict=True)
        ),
        "decode list (ms)": round(list_ms, 2),
        "decode in a loop (ms)": round(loop_ms, 2),
        "files written by to_file (bytes)": on_disk,
        "to_file_like jpeg bytes": len(jpeg_buffer.getvalue()),
        "to_file_like png bytes": len(png_buffer.getvalue()),
        "decode_image(Path) equals the original": bool(torch.equal(from_path, image)),
        "PngEncoder refuses": refusals,
    }
