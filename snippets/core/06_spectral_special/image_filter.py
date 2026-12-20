"""2-D FFT: filtering an image in the frequency domain

From torch-tour core/06, FFT, signal windows and special functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t06_spectral_special.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

FFT = torch.fft


def _pattern_image(size: int) -> torch.Tensor:
    """A synthetic image with slow and fast variation in different places."""
    axis = torch.linspace(-1, 1, size, dtype=torch.float64)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    # A soft blob: only low frequencies.
    image = torch.exp(-((x + 0.35) ** 2 + (y + 0.3) ** 2) / 0.08)
    # A hard-edged square: edges need high frequencies.
    image += 0.8 * ((x > 0.1) & (x < 0.7) & (y > 0.0) & (y < 0.6))
    # Fine stripes in the lower left: one high frequency.
    stripes = 0.5 + 0.5 * torch.sin(2 * torch.pi * (size / 5) * (x + 1) / 2)
    image += 0.6 * stripes * ((x < -0.05) & (y > 0.35))
    return image


def image_filter(cutoff: float = 0.12, kind: str = "low-pass", size: int = 64) -> dict[str, Any]:
    """Transform an image, zero part of its spectrum, transform back.

    A low-pass filter keeps slow variation (blur); a high-pass filter keeps
    edges and fine texture. `cutoff` is in cycles per pixel; 0.5 is the highest
    frequency an image can hold.
    """
    if kind not in ("low-pass", "high-pass"):
        raise ValueError("kind must be 'low-pass' or 'high-pass'")
    image = _pattern_image(size)
    spectrum_ = FFT.fft2(image)

    # The frequency of every bin, as a distance from zero frequency.
    fy = FFT.fftfreq(size).reshape(-1, 1)
    fx = FFT.fftfreq(size).reshape(1, -1)
    radius = torch.sqrt(fx**2 + fy**2)
    keep = radius <= cutoff if kind == "low-pass" else radius > cutoff
    # The mask is built in fft order, so no shifting is needed to apply it.
    filtered = FFT.ifft2(spectrum_ * keep)

    # The same filter with rfft2, which stores half the spectrum.
    half = FFT.rfft2(image)
    half_keep = keep[:, : size // 2 + 1]
    filtered_real = FFT.irfft2(half * half_keep, s=image.shape)
    return {
        "image": image,
        # fftshift only for display: zero frequency in the centre. log1p
        # because the mean (bin 0) is orders of magnitude above the rest.
        "log spectrum (shifted)": torch.log1p(FFT.fftshift(spectrum_).abs()),
        "mask (shifted)": FFT.fftshift(keep).double(),
        "filtered": filtered.real,
        # A mask symmetric under f -> -f keeps the output real, up to rounding.
        "largest imaginary part of ifft2": float(filtered.imag.abs().max()),
        "rfft2 route agrees": bool(torch.allclose(filtered_real, filtered.real, atol=1e-10)),
        "rfft2 output shape": tuple(half.shape),
        "share of spectrum bins kept": float(keep.double().mean()),
        "share of energy kept": float(
            (spectrum_ * keep).abs().square().sum() / spectrum_.abs().square().sum()
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(image_filter())
