"""core/06 · FFT, signal windows and special functions.

The Fourier transform rewrites a signal as a sum of sines, which is where
filtering, spectrograms and fast convolutions come from. Windows decide how
cleanly a finite slice of signal shows its frequencies. The special functions
are the vocabulary of probability and physics (erf, gamma, Bessel), in forms
that stay accurate where the textbook formulas overflow or cancel.

Docs: https://docs.pytorch.org/docs/2.15/fft.html
      https://docs.pytorch.org/docs/2.15/signal.html
      https://docs.pytorch.org/docs/2.15/special.html
      https://docs.pytorch.org/docs/2.15/torch.html#spectral-ops
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch

from torch_tour.registry import Api, Topic, demo

_FFT = (
    "fft ifft rfft irfft hfft ihfft fft2 ifft2 rfft2 irfft2 hfft2 ihfft2 "
    "fftn ifftn rfftn irfftn hfftn ihfftn fftfreq rfftfreq fftshift ifftshift"
)
_SPECTRAL = "stft istft hann_window hamming_window blackman_window bartlett_window kaiser_window"
_WINDOWS = (
    "bartlett blackman cosine exponential gaussian general_cosine general_hamming "
    "hamming hann kaiser nuttall"
)
_SPECIAL = (
    "erf erfc erfcx erfinv ndtr ndtri log_ndtr "
    "gammaln digamma psi polygamma multigammaln gammainc gammaincc "
    "bessel_j0 bessel_j1 bessel_y0 bessel_y1 spherical_bessel_j0 airy_ai "
    "i0 i0e i1 i1e modified_bessel_i0 modified_bessel_i1 modified_bessel_k0 modified_bessel_k1 "
    "scaled_modified_bessel_k0 scaled_modified_bessel_k1 "
    "expit logit log1p expm1 exp2 sinc round entr xlogy xlog1py zeta "
    "softmax log_softmax logsumexp "
    "chebyshev_polynomial_t chebyshev_polynomial_u chebyshev_polynomial_v chebyshev_polynomial_w "
    "shifted_chebyshev_polynomial_t shifted_chebyshev_polynomial_u "
    "shifted_chebyshev_polynomial_v shifted_chebyshev_polynomial_w "
    "hermite_polynomial_h hermite_polynomial_he laguerre_polynomial_l legendre_polynomial_p"
)

TOPIC = Topic(
    id="core/06",
    title="FFT, signal windows and special functions",
    summary=(
        "Spectra of signals and images with torch.fft, short-time Fourier transforms, "
        "every window function with its spectrum, and all of torch.special plotted in families."
    ),
    apis=(
        *(Api(f"torch.fft.{name}") for name in _FFT.split()),
        *(Api(f"torch.{name}") for name in _SPECTRAL.split()),
        # The docs index these under the module that defines them; in code they
        # are called as torch.signal.windows.<name>.
        *(Api(f"torch.signal.windows.windows.{name}") for name in _WINDOWS.split()),
        *(Api(f"torch.special.{name}") for name in _SPECIAL.split()),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/fft.html",
        "https://docs.pytorch.org/docs/2.15/signal.html",
        "https://docs.pytorch.org/docs/2.15/special.html",
        "https://docs.pytorch.org/docs/2.15/generated/torch.stft.html",
    ),
)

FFT = torch.fft
WIN = torch.signal.windows
SP = torch.special


@demo("Spectrum of a mixed signal")
def spectrum(
    f1: float = 5.0,
    f2: float = 12.0,
    amplitude2: float = 0.5,
    noise: float = 0.2,
    sample_rate: int = 128,
    seconds: float = 2.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Two sine waves plus noise, and what `rfft` makes of them.

    In time the mixture is unreadable; in frequency each sine is one spike
    whose height is its amplitude. Frequencies that do not fall exactly on a
    bin (try 5.25 Hz) smear over the neighbouring bins: spectral leakage.
    """
    g = torch.Generator().manual_seed(seed)
    n = int(sample_rate * seconds)
    t = torch.arange(n, dtype=torch.float64) / sample_rate
    signal = torch.sin(2 * torch.pi * f1 * t) + amplitude2 * torch.sin(2 * torch.pi * f2 * t)
    signal = signal + noise * torch.randn(n, dtype=torch.float64, generator=g)

    # rfft returns only the n // 2 + 1 non-negative frequencies: for a real
    # signal the negative half is the mirror image and carries no information.
    coefficients = FFT.rfft(signal)
    frequency = FFT.rfftfreq(n, d=1 / sample_rate)
    # Dividing by n / 2 turns the magnitude of a bin into the amplitude of the
    # sine it represents (the energy is split between +f and -f).
    amplitude = coefficients.abs() / (n / 2)
    strongest = amplitude[1:].topk(2).indices + 1  # skip bin 0, the mean
    return {
        "time": t,
        "signal": signal,
        "frequency": frequency,
        "amplitude": amplitude,
        "two strongest frequencies (Hz)": sorted(frequency[strongest].tolist()),
        "their amplitudes": [round(float(amplitude[i]), 3) for i in sorted(strongest.tolist())],
        "samples": n,
        "rfft output length (n // 2 + 1)": coefficients.numel(),
        # One bin is 1 / duration wide: a longer recording resolves finer frequencies.
        "bin spacing (Hz)": float(frequency[1]),
        # The highest frequency a sampled signal can hold is half the sample rate.
        "highest frequency (Nyquist, Hz)": float(frequency[-1]),
    }


@demo("The transform family: shapes, dtypes and inverses")
def fft_family() -> list[dict[str, Any]]:
    """Every forward/inverse pair of `torch.fft`, with a round trip.

    The naming is a grid: plain (`fft`), real-input (`rfft`), Hermitian-input
    (`hfft`); then 1-D, 2-D (`...2`) and n-D (`...n`); each with an inverse.
    """
    g = torch.Generator().manual_seed(0)
    real = torch.randn(4, 6, 8, dtype=torch.float64, generator=g)
    odd = torch.randn(4, 6, 7, dtype=torch.float64, generator=g)
    compl = torch.complex(real, torch.randn(4, 6, 8, dtype=torch.float64, generator=g))
    shape2, shape3 = (6, 8), (4, 6, 8)

    # name -> (input, forward, inverse, note)
    pairs: dict[str, tuple[torch.Tensor, Callable, Callable, str]] = {
        "fft / ifft": (compl, FFT.fft, FFT.ifft, "complex in, complex out, last dim"),
        "rfft / irfft": (
            real,
            FFT.rfft,
            FFT.irfft,
            "real in; keeps n // 2 + 1 frequencies",
        ),
        "rfft / irfft(n=7), odd length": (
            odd,
            FFT.rfft,
            # irfft cannot know whether the signal had 6 or 7 samples: both
            # give 4 frequencies. It assumes even, so pass n for odd lengths.
            lambda x: FFT.irfft(x, n=7),
            "pass n: an odd length cannot be inferred",
        ),
        "ihfft / hfft": (
            real,
            FFT.ihfft,
            lambda x: FFT.hfft(x, n=8),
            "hfft: half of a Hermitian spectrum in, real out",
        ),
        "fft2 / ifft2": (compl, FFT.fft2, FFT.ifft2, "last two dims"),
        "rfft2 / irfft2": (real, FFT.rfft2, lambda x: FFT.irfft2(x, s=shape2), "real images"),
        "ihfft2 / hfft2": (real, FFT.ihfft2, lambda x: FFT.hfft2(x, s=shape2), ""),
        "fftn / ifftn": (compl, FFT.fftn, FFT.ifftn, "all dims (or dim=...)"),
        "rfftn / irfftn": (real, FFT.rfftn, lambda x: FFT.irfftn(x, s=shape3), "real volumes"),
        "ihfftn / hfftn": (real, FFT.ihfftn, lambda x: FFT.hfftn(x, s=shape3), ""),
    }
    rows = []
    for name, (x, forward, inverse, note) in pairs.items():
        transformed = forward(x)
        back = inverse(transformed)
        rows.append(
            {
                "pair": name,
                "input": f"{tuple(x.shape)} {str(x.dtype).removeprefix('torch.')}",
                "transformed": f"{tuple(transformed.shape)} "
                f"{str(transformed.dtype).removeprefix('torch.')}",
                "round trip error": float((back - x).abs().max()),
                "note": note,
            }
        )
    return rows


@demo("Frequency bins: fftfreq, rfftfreq, fftshift")
def frequency_bins(n: int = 8, sample_rate: float = 8.0) -> dict[str, Any]:
    """Which frequency each output element of an FFT stands for, and how to reorder them."""
    spacing = 1 / sample_rate
    bins = FFT.fftfreq(n, d=spacing)
    return {
        # fft output order: zero, the positive frequencies, then the negative
        # ones from most negative up to -1 bin.
        "fftfreq(n, d=1/sample_rate)": bins,
        # rfft keeps the non-negative half only (for even n the Nyquist bin
        # appears with a positive sign here).
        "rfftfreq(n, d=1/sample_rate)": FFT.rfftfreq(n, d=spacing),
        # fftshift rotates zero frequency to the middle, the order a plot wants.
        "fftshift(fftfreq)": FFT.fftshift(bins),
        # ifftshift undoes it. For odd n the two differ, so do not use fftshift twice.
        "ifftshift(fftshift(x)) == x": bool(torch.equal(FFT.ifftshift(FFT.fftshift(bins)), bins)),
        "fftshift(fftshift(x)) == x for n = 5": bool(
            torch.equal(FFT.fftshift(FFT.fftshift(torch.arange(5))), torch.arange(5))
        ),
        "fftshift(arange(5))": FFT.fftshift(torch.arange(5)),
        # In 2-D, shift only the frequency dims you mean to shift.
        "fftshift(arange(6).reshape(2, 3), dim=1)": FFT.fftshift(
            torch.arange(6).reshape(2, 3), dim=1
        ),
    }


@demo("Normalization conventions")
def norm_conventions(n: int = 64, seed: int = 0) -> list[dict[str, Any]]:
    """Where the factor 1/n goes: `norm="backward"`, `"ortho"` or `"forward"`.

    Pick one and use it for both directions. Mixing conventions between a
    forward and an inverse call scales the result by n or 1/n without any error.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, dtype=torch.float64, generator=g)
    energy = x.square().sum()
    rows = []
    for norm, forward_factor in (("backward", "1"), ("ortho", "1/sqrt(n)"), ("forward", "1/n")):
        spectrum_ = FFT.fft(x, norm=norm)
        rows.append(
            {
                "norm": norm,
                "forward scales by": forward_factor,
                # Bin 0 is the sum of the samples times the forward factor.
                "X[0] / sum(x)": float(spectrum_[0].real / x.sum()),
                # Parseval: only "ortho" preserves the energy of the signal.
                "sum|X|² / sum|x|²": float(spectrum_.abs().square().sum() / energy),
                "ifft(fft(x)) error with the same norm": float(
                    (FFT.ifft(spectrum_, norm=norm).real - x).abs().max()
                ),
            }
        )
    return rows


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


@demo("2-D FFT: filtering an image in the frequency domain")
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


@demo("Short-time Fourier transform: a spectrogram and back")
def spectrogram(
    n_fft: int = 128, hop_length: int = 32, sample_rate: int = 1000, seconds: float = 2.0
) -> dict[str, Any]:
    """`torch.stft` of a rising chirp plus a steady tone, and `torch.istft` to invert it.

    One FFT says which frequencies a signal has but not when. The STFT slides a
    window along the signal and transforms each piece. `n_fft` trades the two
    resolutions against each other: longer windows separate close frequencies
    and blur events in time.
    """
    n = int(sample_rate * seconds)
    t = torch.arange(n, dtype=torch.float32) / sample_rate
    # A chirp sweeping 50 -> 400 Hz (the phase is the integral of the frequency)...
    chirp = torch.sin(2 * torch.pi * (50 * t + (350 / (2 * seconds)) * t**2))
    # ...a constant 120 Hz tone, and a click in the middle.
    signal = chirp + 0.5 * torch.sin(2 * torch.pi * 120 * t)
    signal[n // 2] += 4.0

    # periodic=True (the default) is the right window for spectral analysis:
    # shifted copies of it add up to a constant, which istft relies on.
    window = torch.hann_window(n_fft)
    # return_complex=True is required for real input: the old real-pair
    # output is gone.
    stft = torch.stft(
        signal, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True
    )
    try:
        restored = torch.istft(stft, n_fft=n_fft, hop_length=hop_length, window=window)
        # The frames cover hop_length * (frames - 1) samples, which can be a
        # little less than the signal; compare the part that came back.
        round_trip: float | str = float((restored - signal[: restored.numel()]).abs().max())
    except RuntimeError:
        # Inversion divides by the summed (squared) windows. With no overlap a
        # Hann window leaves samples of weight zero between frames, and istft
        # refuses rather than divide by zero.
        round_trip = "istft refused: the windows do not overlap enough to cover every sample"

    magnitude_db = 20 * torch.log10(stft.abs() + 1e-6)
    frames = stft.shape[1]
    quarter = frames // 4
    loudest = stft.abs()[:, quarter].argmax()
    return {
        "signal": signal,
        "time": t,
        "decibels": magnitude_db,
        "frame times": torch.arange(frames) * hop_length / sample_rate,
        "bin frequencies": FFT.rfftfreq(n_fft, d=1 / sample_rate),
        # (n_fft // 2 + 1) frequencies by (1 + n // hop) frames with center=True.
        "stft shape (frequencies, frames)": tuple(stft.shape),
        "stft dtype": str(stft.dtype),
        "frequency resolution (Hz)": sample_rate / n_fft,
        "time step between frames (ms)": 1000 * hop_length / sample_rate,
        "loudest frequency a quarter of the way in (Hz)": float(loudest) * sample_rate / n_fft,
        "chirp frequency at that moment (Hz)": 50 + 350 * (quarter * hop_length / n),
        "istft(stft(x)) max error": round_trip,
    }


@demo("Window functions of the torch namespace")
def window_functions(length: int = 32, beta: float = 12.0) -> dict[str, Any]:
    """The five windows that live next to `stft`, in their periodic and symmetric forms.

    A window fades a slice of signal to zero at both ends, so the FFT does not
    see a jump where the slice wraps around.
    """
    periodic = {
        "hann_window": torch.hann_window(length),
        "hamming_window": torch.hamming_window(length),
        "blackman_window": torch.blackman_window(length),
        "bartlett_window": torch.bartlett_window(length),
        # kaiser_window only accepts beta together with periodic.
        "kaiser_window": torch.kaiser_window(length, periodic=True, beta=beta),
    }
    symmetric = torch.hann_window(length, periodic=False)
    # periodic=True returns the first `length` points of a symmetric window of
    # length + 1: the missing endpoint is the first point of the next period.
    longer = torch.hann_window(length + 1, periodic=False)
    hop = length // 2
    overlap_added = periodic["hann_window"][:hop] + periodic["hann_window"][hop:]
    return {
        "windows": periodic,
        "hann_window(periodic=False)": symmetric,
        "periodic == symmetric of length + 1 without its last point": bool(
            torch.allclose(periodic["hann_window"], longer[:-1])
        ),
        "symmetric window is a palindrome": bool(torch.allclose(symmetric, symmetric.flip(0))),
        # Half-overlapping periodic Hann windows sum to exactly 1: every sample
        # of the signal gets the same total weight.
        "periodic Hann at 50% overlap sums to": [
            round(float(overlap_added.min()), 6),
            round(float(overlap_added.max()), 6),
        ],
        # torch.signal.windows has the same windows with sym instead of periodic.
        "hann_window(n) == signal.windows.hann(n, sym=False)": bool(
            torch.allclose(periodic["hann_window"], WIN.hann(length, sym=False))
        ),
        "kaiser_window(n, beta) == signal.windows.kaiser(n, beta, sym=False)": bool(
            torch.allclose(
                periodic["kaiser_window"], WIN.kaiser(length, beta=beta, sym=False), atol=1e-6
            )
        ),
        "default dtype": str(periodic["hann_window"].dtype),
    }


def all_windows(
    length: int, beta: float = 12.0, std: float = 0.15, tau: float = 0.3
) -> dict[str, torch.Tensor]:
    """The eleven windows of `torch.signal.windows` at one length."""
    kw = {"dtype": torch.float64}
    return {
        "bartlett": WIN.bartlett(length, **kw),  # a triangle
        "blackman": WIN.blackman(length, **kw),
        "cosine": WIN.cosine(length, **kw),  # half a sine period
        # exponential and gaussian take their width in samples; here it is given
        # as a fraction of the window length so that it scales with `length`.
        "exponential": WIN.exponential(length, tau=tau * length, **kw),
        "gaussian": WIN.gaussian(length, std=std * length, **kw),
        # general_cosine sums cosines with the given coefficients: these five
        # are the "flat top" window, used to read amplitudes accurately.
        "general_cosine": WIN.general_cosine(
            length, a=[0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368], **kw
        ),
        # general_hamming(alpha) = alpha - (1 - alpha) cos(...): 0.5 is Hann, 0.54 Hamming.
        "general_hamming": WIN.general_hamming(length, alpha=0.7, **kw),
        "hamming": WIN.hamming(length, **kw),
        "hann": WIN.hann(length, **kw),
        # kaiser's beta slides between a rectangle (0) and a narrow bell (large).
        "kaiser": WIN.kaiser(length, beta=beta, **kw),
        "nuttall": WIN.nuttall(length, **kw),
    }


@demo("torch.signal.windows: every window and its spectrum")
def signal_windows(
    length: int = 64, beta: float = 12.0, std: float = 0.15, tau: float = 0.3
) -> dict[str, Any]:
    """All eleven windows with the two numbers that characterise their spectra.

    The spectrum of a window is what a pure tone turns into after windowing. A
    wide main lobe blurs neighbouring frequencies together; high side lobes let
    a strong tone hide a weak one far away. Every window trades one for the other.
    """
    windows = all_windows(length, beta=beta, std=std, tau=tau)
    # Zero-padding the FFT samples the window's continuous spectrum densely.
    padded = 64 * length
    # Frequency in units of FFT bins of a length-`length` transform.
    bins = torch.arange(padded // 2 + 1, dtype=torch.float64) / 64
    spectra, table = {}, []
    for name, window in windows.items():
        magnitude = FFT.rfft(window, n=padded).abs()
        decibels = 20 * torch.log10(magnitude / magnitude.max() + 1e-12)
        spectra[name] = decibels
        # The main lobe ends at the first local minimum of the spectrum. The
        # search starts once the spectrum has dropped 6 dB, so that ripple on
        # a flat top is not mistaken for the end of the lobe.
        below = (decibels < -6).nonzero()
        start = int(below[0]) if below.numel() else decibels.numel() - 1
        rising = (decibels[start + 1 :] > decibels[start:-1]).nonzero()
        if rising.numel():
            null = start + int(rising[0])
            main_lobe = round(2 * float(bins[null]), 2)
            side_lobe = round(float(decibels[null:].max()), 1)
        else:
            # A spectrum that only ever falls has no side lobes at all.
            main_lobe, side_lobe = None, None
        table.append(
            {
                "window": name,
                "main lobe width (bins)": main_lobe,
                "highest side lobe (dB)": side_lobe,
                # The mean of the window: how much of a tone's amplitude survives.
                "coherent gain": round(float(window.mean()), 3),
            }
        )
    return {"windows": windows, "spectra (dB)": spectra, "bins": bins, "table": table}


def special_families() -> dict[str, tuple[tuple[float, float], dict[str, Callable]]]:
    """family -> ((x_min, x_max), {label: function of one tensor})."""

    def two(value: float) -> Callable[[torch.Tensor], torch.Tensor]:
        # Several functions take a second tensor argument of the same dtype.
        return lambda x: torch.full_like(x, value)

    return {
        "error functions and the normal distribution": (
            (-3.0, 3.0),
            {
                "erf": SP.erf,
                "erfc": SP.erfc,
                # erfcx = exp(x²) erfc(x): erfc with its steep decay divided out.
                "erfcx": SP.erfcx,
                "erfinv": SP.erfinv,
                # ndtr is the standard normal CDF, ndtri its inverse (the
                # quantile function), log_ndtr its logarithm.
                "ndtr": SP.ndtr,
                "ndtri": SP.ndtri,
                "log_ndtr": SP.log_ndtr,
            },
        ),
        "gamma family": (
            (-3.0, 5.0),
            {
                # log|Γ(x)|: poles at 0, -1, -2, ...
                "gammaln": SP.gammaln,
                # digamma is the derivative of gammaln; psi is another name for it.
                "digamma": SP.digamma,
                "psi": SP.psi,
                "polygamma(1, x)": lambda x: SP.polygamma(1, x),
                "polygamma(2, x)": lambda x: SP.polygamma(2, x),
                # The multivariate log-gamma, meaningful for x > (p - 1) / 2 only.
                "multigammaln(x, p=2)": lambda x: torch.where(
                    x > 0.5, SP.multigammaln(x, 2), torch.nan
                ),
                # The regularized incomplete gamma functions: the CDF of a
                # gamma distribution with shape 2, and one minus it.
                "gammainc(2, x)": lambda x: SP.gammainc(two(2.0)(x), x),
                "gammaincc(2, x)": lambda x: SP.gammaincc(two(2.0)(x), x),
            },
        ),
        "Bessel functions": (
            (-10.0, 20.0),
            {
                "bessel_j0": SP.bessel_j0,
                "bessel_j1": SP.bessel_j1,
                # The second-kind functions are singular at 0 and undefined below.
                "bessel_y0": SP.bessel_y0,
                "bessel_y1": SP.bessel_y1,
                # sin(x) / x
                "spherical_bessel_j0": SP.spherical_bessel_j0,
                "airy_ai": SP.airy_ai,
            },
        ),
        "modified Bessel functions": (
            (-4.0, 4.0),
            {
                "i0": SP.i0,
                "i1": SP.i1,
                # The e-suffixed versions are scaled by exp(-|x|) and stay bounded.
                "i0e": SP.i0e,
                "i1e": SP.i1e,
                "modified_bessel_i0": SP.modified_bessel_i0,
                "modified_bessel_i1": SP.modified_bessel_i1,
                "modified_bessel_k0": SP.modified_bessel_k0,
                "modified_bessel_k1": SP.modified_bessel_k1,
                # Scaled by exp(x), which cancels the exponential decay of K.
                "scaled_modified_bessel_k0": SP.scaled_modified_bessel_k0,
                "scaled_modified_bessel_k1": SP.scaled_modified_bessel_k1,
            },
        ),
        "logistic, entropy and friends": (
            (-2.0, 2.0),
            {
                "expit": SP.expit,  # the sigmoid
                "logit": SP.logit,  # its inverse, defined on (0, 1)
                "log1p": SP.log1p,
                "expm1": SP.expm1,
                "exp2": SP.exp2,
                "sinc": SP.sinc,  # sin(pi x) / (pi x)
                "round": SP.round,
                # entr = -x ln(x): one term of an entropy sum; -inf for x < 0.
                "entr": SP.entr,
                "xlogy(x, x)": lambda x: SP.xlogy(x, x),
                "xlog1py(x, x)": lambda x: SP.xlog1py(x, x),
            },
        ),
        "zeta": (
            (1.05, 6.0),
            {
                # The Hurwitz zeta function sum_k 1 / (k + q)^x; q = 1 is Riemann's.
                "zeta(x, 1)": lambda x: SP.zeta(x, two(1.0)(x)),
                "zeta(x, 2)": lambda x: SP.zeta(x, two(2.0)(x)),
                "zeta(x, 0.5)": lambda x: SP.zeta(x, two(0.5)(x)),
                "zeta(2, x)": lambda x: SP.zeta(two(2.0)(x), x),
            },
        ),
    }


@demo("Gallery of special functions")
def special_gallery(
    family: str = "error functions and the normal distribution", points: int = 601
) -> dict[str, Any]:
    """Evaluate one family of `torch.special` functions on a grid of x values."""
    families = special_families()
    if family not in families:
        raise ValueError(f"family must be one of {list(families)}")
    (low, high), functions = families[family]
    # float64 because several curves (erfcx, gammaln, the Bessel K functions)
    # span many orders of magnitude, and float32 rounding would show as noise.
    x = torch.linspace(low, high, points, dtype=torch.float64)
    return {
        "family": family,
        "x": x,
        # Outside a function's domain the result is nan or inf rather than an
        # error, so every curve can be evaluated on the whole grid and the
        # plot simply shows a gap there.
        "curves": {name: fn(x) for name, fn in functions.items()},
        # Returned so that the notebook's dropdown never lists a family that
        # does not exist.
        "choices": list(families),
    }


def polynomial_families() -> dict[str, tuple[tuple[float, float], Callable]]:
    """name -> ((x_min, x_max), function(x, n))."""
    return {
        # Chebyshev polynomials of the four kinds live on [-1, 1]...
        "chebyshev_polynomial_t": ((-1.0, 1.0), SP.chebyshev_polynomial_t),
        "chebyshev_polynomial_u": ((-1.0, 1.0), SP.chebyshev_polynomial_u),
        "chebyshev_polynomial_v": ((-1.0, 1.0), SP.chebyshev_polynomial_v),
        "chebyshev_polynomial_w": ((-1.0, 1.0), SP.chebyshev_polynomial_w),
        # ...and the shifted ones are the same curves moved to [0, 1].
        "shifted_chebyshev_polynomial_t": ((0.0, 1.0), SP.shifted_chebyshev_polynomial_t),
        "shifted_chebyshev_polynomial_u": ((0.0, 1.0), SP.shifted_chebyshev_polynomial_u),
        "shifted_chebyshev_polynomial_v": ((0.0, 1.0), SP.shifted_chebyshev_polynomial_v),
        "shifted_chebyshev_polynomial_w": ((0.0, 1.0), SP.shifted_chebyshev_polynomial_w),
        # Hermite: "physicists'" H and "probabilists'" He differ by scaling.
        "hermite_polynomial_h": ((-2.0, 2.0), SP.hermite_polynomial_h),
        "hermite_polynomial_he": ((-3.0, 3.0), SP.hermite_polynomial_he),
        "laguerre_polynomial_l": ((0.0, 8.0), SP.laguerre_polynomial_l),
        "legendre_polynomial_p": ((-1.0, 1.0), SP.legendre_polynomial_p),
    }


@demo("Orthogonal polynomials")
def polynomials(
    family: str = "chebyshev_polynomial_t", max_degree: int = 4, points: int = 201
) -> dict[str, Any]:
    """Degrees 0 to `max_degree` of one polynomial family from `torch.special`.

    Each family is orthogonal under its own weight on its own interval, which
    makes it a well-conditioned basis for fitting (compare the monomials
    1, x, x², ... whose design matrix degrades quickly; see core/05).
    """
    families = polynomial_families()
    if family not in families:
        raise ValueError(f"family must be one of {list(families)}")
    (low, high), polynomial = families[family]
    x = torch.linspace(low, high, points, dtype=torch.float64)
    # The degree is passed as a tensor and broadcasts against x.
    curves = {f"n = {n}": polynomial(x, torch.tensor(n)) for n in range(max_degree + 1)}
    out: dict[str, Any] = {"family": family, "x": x, "curves": curves, "choices": list(families)}
    if family == "chebyshev_polynomial_t":
        # The defining property of T_n: T_n(cos θ) = cos(n θ).
        theta = torch.linspace(0, torch.pi, 50, dtype=torch.float64)
        n = torch.tensor(max_degree)
        out["T_n(cos θ) == cos(n θ)"] = bool(
            torch.allclose(polynomial(theta.cos(), n), (max_degree * theta).cos(), atol=1e-9)
        )
    return out


@demo("Why the special variants exist: accuracy at the extremes")
def special_numerics() -> list[dict[str, Any]]:
    """The naive formula next to the special function, where the naive one breaks.

    Most of `torch.special` is not new mathematics. It is known functions
    rearranged so that they neither overflow, underflow nor cancel.
    """
    f32 = torch.float32

    def t(value: float) -> torch.Tensor:
        return torch.tensor(value, dtype=f32)

    logits = torch.tensor([0.0, 1000.0], dtype=f32)
    cases = {
        # 1 + 1e-10 rounds to exactly 1 in float32, so the naive log returns 0.
        "log1p(1e-10)  vs  log(1 + 1e-10)": (SP.log1p(t(1e-10)), torch.log(1 + t(1e-10))),
        "expm1(1e-10)  vs  exp(1e-10) - 1": (SP.expm1(t(1e-10)), torch.exp(t(1e-10)) - 1),
        # erf(5) rounds to 1, so 1 - erf loses everything; erfc keeps the tail.
        "erfc(5)  vs  1 - erf(5)": (SP.erfc(t(5.0)), 1 - SP.erf(t(5.0))),
        # erfc(15) underflows to 0; the scaled erfcx is still an ordinary number.
        "erfcx(15)  vs  exp(15²) * erfc(15)": (
            SP.erfcx(t(15.0)),
            torch.exp(t(225.0)) * SP.erfc(t(15.0)),
        ),
        # The log-probability far in the tail of a normal distribution.
        "log_ndtr(-40)  vs  log(ndtr(-40))": (SP.log_ndtr(t(-40.0)), torch.log(SP.ndtr(t(-40.0)))),
        # 0 * log(0) should be 0 in an entropy sum, not nan.
        "xlogy(0, 0)  vs  0 * log(0)": (SP.xlogy(t(0.0), t(0.0)), t(0.0) * torch.log(t(0.0))),
        "xlog1py(0, -1)  vs  0 * log1p(-1)": (
            SP.xlog1py(t(0.0), t(-1.0)),
            t(0.0) * torch.log1p(t(-1.0)),
        ),
        # I0 grows like exp(x) and overflows; the scaled version does not.
        "log(i0e(100)) + 100  vs  log(i0(100))": (
            torch.log(SP.i0e(t(100.0))) + 100,
            torch.log(SP.i0(t(100.0))),
        ),
        # exp(1000) overflows inside the naive forms.
        "logsumexp([0, 1000])  vs  log(sum(exp(...)))": (
            SP.logsumexp(logits, dim=0),
            torch.log(torch.exp(logits).sum()),
        ),
        "log_softmax([0, 1000])[0]  vs  log(softmax(...))[0]": (
            SP.log_softmax(logits, dim=0)[0],
            torch.log(SP.softmax(logits, dim=0))[0],
        ),
        # Γ(40) = 39! does not fit in float32; its logarithm is a small number.
        "gammaln(40)  vs  log(1 * 2 * ... * 39)": (
            SP.gammaln(t(40.0)),
            torch.log(torch.arange(1, 40, dtype=f32).prod()),
        ),
        # logit(1) is inf; eps clamps the input into [eps, 1 - eps] first.
        "logit(1, eps=1e-6)  vs  logit(1)": (SP.logit(t(1.0), eps=1e-6), SP.logit(t(1.0))),
    }
    return [
        {"comparison": name, "special function": float(good), "naive formula": float(naive)}
        for name, (good, naive) in cases.items()
    ]


@demo("Identities and aliases")
def special_identities() -> dict[str, Any]:
    """Known values and relations, as a check that each function is the one you think it is."""
    x = torch.linspace(0.1, 3.0, 30, dtype=torch.float64)
    p = torch.linspace(0.01, 0.99, 30, dtype=torch.float64)
    two = torch.full_like(x, 2.0)
    logits = torch.tensor([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]], dtype=torch.float64)

    def same(a: torch.Tensor, b: torch.Tensor) -> bool:
        return bool(torch.allclose(a, b, atol=1e-9, equal_nan=True))

    return {
        "zeta(2, 1) == pi² / 6": math.isclose(
            float(SP.zeta(torch.tensor(2.0).double(), torch.tensor(1.0).double())),
            math.pi**2 / 6,
            rel_tol=1e-12,
        ),
        "gammaln(5) == log(4!)": math.isclose(
            float(SP.gammaln(torch.tensor(5.0).double())), math.log(24), rel_tol=1e-12
        ),
        "psi is digamma": same(SP.psi(x), SP.digamma(x)),
        "polygamma(0, x) == digamma(x)": same(SP.polygamma(0, x), SP.digamma(x)),
        "polygamma(1, 1) == pi² / 6": math.isclose(
            float(SP.polygamma(1, torch.tensor(1.0).double())), math.pi**2 / 6, rel_tol=1e-9
        ),
        "gammainc(a, x) + gammaincc(a, x) == 1": same(
            SP.gammainc(two, x) + SP.gammaincc(two, x), torch.ones_like(x)
        ),
        "erf(x) + erfc(x) == 1": same(SP.erf(x) + SP.erfc(x), torch.ones_like(x)),
        "erfinv(erf(x)) == x": same(SP.erfinv(SP.erf(x)), x),
        "erfcx(x) == exp(x²) erfc(x)": same(SP.erfcx(x), torch.exp(x**2) * SP.erfc(x)),
        "ndtr(x) == (1 + erf(x / sqrt(2))) / 2": same(
            SP.ndtr(x), (1 + SP.erf(x / math.sqrt(2))) / 2
        ),
        "ndtri(ndtr(x)) == x": same(SP.ndtri(SP.ndtr(x)), x),
        "log_ndtr(x) == log(ndtr(x))": same(SP.log_ndtr(x), SP.ndtr(x).log()),
        "logit(expit(x)) == x": same(SP.logit(SP.expit(x)), x),
        "expit is torch.sigmoid": same(SP.expit(x), torch.sigmoid(x)),
        "entr(p) == -p log(p)": same(SP.entr(p), -p * p.log()),
        "entr(0) == 0 and entr(-1) == -inf": (
            float(SP.entr(torch.tensor(0.0))),
            float(SP.entr(torch.tensor(-1.0))),
        ),
        "sinc(0) == 1": float(SP.sinc(torch.tensor(0.0))) == 1.0,
        "spherical_bessel_j0(x) == sin(x) / x": same(SP.spherical_bessel_j0(x), x.sin() / x),
        "i0e(x) == exp(-|x|) i0(x)": same(SP.i0e(x), torch.exp(-x.abs()) * SP.i0(x)),
        "i1e(x) == exp(-|x|) i1(x)": same(SP.i1e(x), torch.exp(-x.abs()) * SP.i1(x)),
        "modified_bessel_i0 is i0": same(SP.modified_bessel_i0(x), SP.i0(x)),
        "modified_bessel_i1 is i1": same(SP.modified_bessel_i1(x), SP.i1(x)),
        "scaled_modified_bessel_k0(x) == exp(x) k0(x)": same(
            SP.scaled_modified_bessel_k0(x), torch.exp(x) * SP.modified_bessel_k0(x)
        ),
        "scaled_modified_bessel_k1(x) == exp(x) k1(x)": same(
            SP.scaled_modified_bessel_k1(x), torch.exp(x) * SP.modified_bessel_k1(x)
        ),
        # The Wronskian of J and Y: a classic cross-check of all four functions.
        "j1(x) y0(x) - j0(x) y1(x) == 2 / (pi x)": same(
            SP.bessel_j1(x) * SP.bessel_y0(x) - SP.bessel_j0(x) * SP.bessel_y1(x),
            2 / (torch.pi * x),
        ),
        "airy_ai(0) == 0.355028...": round(float(SP.airy_ai(torch.tensor(0.0).double())), 6),
        "multigammaln(x, 1) == gammaln(x)": same(SP.multigammaln(x, 1), SP.gammaln(x)),
        "exp2(x) == 2 ** x": same(SP.exp2(x), 2**x),
        "round([0.5, 1.5, 2.5])": SP.round(torch.tensor([0.5, 1.5, 2.5])).tolist(),
        "softmax rows sum to 1": same(SP.softmax(logits, dim=1).sum(dim=1), torch.ones(2).double()),
        "log_softmax == x - logsumexp(x)": same(
            SP.log_softmax(logits, dim=1), logits - SP.logsumexp(logits, dim=1, keepdim=True)
        ),
        "special.softmax is torch.softmax": same(
            SP.softmax(logits, dim=1), torch.softmax(logits, dim=1)
        ),
        "xlog1py(x, x) == x log1p(x)": same(SP.xlog1py(x, x), x * torch.log1p(x)),
    }
