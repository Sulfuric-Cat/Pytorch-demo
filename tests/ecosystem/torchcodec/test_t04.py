"""Check torchcodec/04's claims about image decoding and encoding (no FFmpeg needed)."""

from __future__ import annotations

import pytest

pytest.importorskip("torchcodec")
pytest.importorskip("PIL")

from torch_tour.ecosystem.torchcodec import t04_images as topic


def test_lossless_formats_round_trip_exactly():
    rows = {r["format"]: r for r in topic.formats()["rows"] if "shape" in r}
    for fmt in ("png", "webp (lossless)"):
        assert rows[fmt]["mean abs error (0-255)"] == 0.0
    assert rows["jpeg"]["mean abs error (0-255)"] > 0
    for row in rows.values():
        assert row["shape"] == (3, 96, 128)
    # decode_image picks the same decoder as the dedicated function.
    assert rows["jpeg"]["same as decode_image"] and rows["png"]["same as decode_image"]


def test_unknown_format_is_refused():
    assert "Unsupported or unrecognized image format" in topic.formats()["BMP and other formats"]


def test_read_modes_dtypes_rotation_and_animation():
    out = topic.read_modes()
    assert out["modes"]["UNCHANGED"] == (4, 48, 64)
    assert out["modes"]["GRAY"] == (1, 48, 64)
    assert out["modes"]["GRAY_ALPHA"] == (2, 48, 64)
    assert out["modes"]["RGB"] == (3, 48, 64)
    assert out["modes"]["RGBA is RGB_ALPHA"] is True
    assert out["dtypes"]["output_dtype=auto"].startswith("torch.uint16")
    assert out["dtypes"]["16-bit file metadata.bit_depth"] == 16
    # The 40 x 20 photo is tagged "rotate 90": metadata and pixels are upright.
    assert out["rotation"]["metadata width x height"] == "20 x 40"
    assert out["rotation"]["decoded shape (C, H, W)"] == (3, 40, 20)
    assert out["animation"]["decode_gif shape (N, C, H, W)"] == (4, 3, 24, 24)
    # Left half transparent, right half opaque.
    alpha = out["alpha"][0]
    assert int(alpha[:, :32].max()) == 0 and int(alpha[:, 32:].min()) == 255


def test_jpeg_quality_and_png_levels():
    out = topic.quality_curves(qualities="5,50,95")
    jpeg = out["jpeg"]
    assert jpeg["bytes"] == sorted(jpeg["bytes"])
    assert jpeg["PSNR (dB)"] == sorted(jpeg["PSNR (dB)"])
    assert all(row["lossless"] for row in out["png"])
    sizes = [row["bytes"] for row in out["png"]]
    # Level 0 stores without compression; level 9 is the smallest or close to it.
    assert sizes[0] > out["raw bytes"] and sizes[9] < sizes[1]


def test_batches_and_destinations():
    out = topic.batches_and_destinations(batch=3)
    assert out["type returned for a list"] == "list" and out["len"] == 3
    assert out["list equals one by one"]
    assert out["to_file_like png bytes"] == out["files written by to_file (bytes)"]["image.png"]
    assert out["decode_image(Path) equals the original"]
    assert all(v != "accepted" for v in out["PngEncoder refuses"].values())
