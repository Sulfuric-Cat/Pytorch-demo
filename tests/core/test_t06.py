"""Check that core/06 shows what its comments claim about FFTs, windows and special functions."""

from __future__ import annotations

import math

import pytest
import torch

from torch_tour.core import t06_spectral_special as topic


def test_spectrum_finds_both_sines():
    out = topic.spectrum(f1=5.0, f2=12.0, amplitude2=0.5, noise=0.0)
    assert out["two strongest frequencies (Hz)"] == [5.0, 12.0]
    # Without noise, |X| / (n / 2) is exactly the amplitude of each sine.
    assert out["their amplitudes"] == pytest.approx([1.0, 0.5], abs=1e-6)
    assert out["rfft output length (n // 2 + 1)"] == out["samples"] // 2 + 1
    assert out["bin spacing (Hz)"] == 0.5
    assert out["highest frequency (Nyquist, Hz)"] == 64.0


def test_off_bin_frequency_leaks():
    on_bin = topic.spectrum(f1=5.0, amplitude2=0.0, noise=0.0)["amplitude"]
    off_bin = topic.spectrum(f1=5.25, amplitude2=0.0, noise=0.0)["amplitude"]
    # On a bin the energy sits in one place; between bins it spreads out.
    assert int((on_bin > 0.01).sum()) == 1
    assert int((off_bin > 0.01).sum()) > 5


def test_every_transform_pair_round_trips():
    rows = topic.fft_family()
    assert len(rows) == 10
    for row in rows:
        assert row["round trip error"] < 1e-12, row["pair"]
    by_pair = {row["pair"]: row for row in rows}
    # The real-input transforms keep n // 2 + 1 = 5 of 8 frequencies.
    assert by_pair["rfft / irfft"]["transformed"] == "(4, 6, 5) complex128"
    assert by_pair["fft / ifft"]["transformed"] == "(4, 6, 8) complex128"


def test_irfft_assumes_even_length():
    x = torch.randn(7, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    assert torch.fft.irfft(torch.fft.rfft(x)).numel() == 6
    assert torch.allclose(torch.fft.irfft(torch.fft.rfft(x), n=7), x)


def test_frequency_bins_and_shifts():
    out = topic.frequency_bins(n=8, sample_rate=8.0)
    assert out["fftfreq(n, d=1/sample_rate)"].tolist() == [0, 1, 2, 3, -4, -3, -2, -1]
    assert out["rfftfreq(n, d=1/sample_rate)"].tolist() == [0, 1, 2, 3, 4]
    assert out["fftshift(fftfreq)"].tolist() == [-4, -3, -2, -1, 0, 1, 2, 3]
    assert out["ifftshift(fftshift(x)) == x"] is True
    # For odd n, shifting twice is not the identity.
    assert out["fftshift(fftshift(x)) == x for n = 5"] is False
    assert out["fftshift(arange(5))"].tolist() == [3, 4, 0, 1, 2]
    assert out["fftshift(arange(6).reshape(2, 3), dim=1)"].tolist() == [[2, 0, 1], [5, 3, 4]]


def test_parseval_only_with_ortho():
    n = 64
    rows = {row["norm"]: row for row in topic.norm_conventions(n=n)}
    assert rows["ortho"]["sum|X|² / sum|x|²"] == pytest.approx(1.0)
    assert rows["backward"]["sum|X|² / sum|x|²"] == pytest.approx(n)
    assert rows["forward"]["sum|X|² / sum|x|²"] == pytest.approx(1 / n)
    assert rows["backward"]["X[0] / sum(x)"] == pytest.approx(1.0)
    assert rows["ortho"]["X[0] / sum(x)"] == pytest.approx(1 / math.sqrt(n))
    for row in rows.values():
        assert row["ifft(fft(x)) error with the same norm"] < 1e-12


def test_mixing_conventions_scales_silently():
    x = torch.randn(16, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    # The default forward transform does not scale, and ifft(norm="forward")
    # does not either, so the factor 1/n is never applied.
    mixed = torch.fft.ifft(torch.fft.fft(x), norm="forward").real
    assert torch.allclose(mixed, x * 16)


@pytest.mark.parametrize("kind", ["low-pass", "high-pass"])
def test_image_filter(kind):
    out = topic.image_filter(cutoff=0.12, kind=kind)
    assert out["largest imaginary part of ifft2"] < 1e-12
    assert out["rfft2 route agrees"] is True
    assert out["rfft2 output shape"] == (64, 33)
    assert out["filtered"].shape == out["image"].shape


def test_low_and_high_pass_split_the_energy():
    low = topic.image_filter(cutoff=0.12, kind="low-pass")
    high = topic.image_filter(cutoff=0.12, kind="high-pass")
    assert low["share of energy kept"] + high["share of energy kept"] == pytest.approx(1.0)
    assert low["share of spectrum bins kept"] + high["share of spectrum bins kept"] == 1.0
    # Most energy of a natural-looking image is in a few low frequencies.
    assert low["share of energy kept"] > 0.8 > low["share of spectrum bins kept"]
    with pytest.raises(ValueError):
        topic.image_filter(kind="band-pass")


def test_spectrogram_shape_and_inverse():
    out = topic.spectrogram(n_fft=128, hop_length=32, sample_rate=1000, seconds=2.0)
    # center=True: n_fft // 2 + 1 frequencies by 1 + n // hop frames.
    assert out["stft shape (frequencies, frames)"] == (65, 1 + 2000 // 32)
    assert out["stft dtype"] == "torch.complex64"
    assert out["istft(stft(x)) max error"] < 1e-5
    # The loudest bin follows the chirp to within one bin.
    assert out["loudest frequency a quarter of the way in (Hz)"] == pytest.approx(
        out["chirp frequency at that moment (Hz)"], abs=out["frequency resolution (Hz)"]
    )


def test_istft_refuses_without_overlap():
    out = topic.spectrogram(n_fft=128, hop_length=128)
    assert out["istft(stft(x)) max error"].startswith("istft refused")


def test_torch_namespace_windows():
    out = topic.window_functions(length=32, beta=12.0)
    assert set(out["windows"]) == {
        "hann_window",
        "hamming_window",
        "blackman_window",
        "bartlett_window",
        "kaiser_window",
    }
    assert out["periodic == symmetric of length + 1 without its last point"] is True
    assert out["symmetric window is a palindrome"] is True
    assert out["periodic Hann at 50% overlap sums to"] == [1.0, 1.0]
    assert out["hann_window(n) == signal.windows.hann(n, sym=False)"] is True
    assert out["kaiser_window(n, beta) == signal.windows.kaiser(n, beta, sym=False)"] is True
    assert out["default dtype"] == "torch.float32"
    symmetric = out["hann_window(periodic=False)"]
    assert symmetric[0] == 0 and symmetric[-1] == 0


@pytest.mark.parametrize("length", [16, 33])
def test_signal_windows_are_symmetric_and_peak_at_one(length):
    windows = topic.all_windows(length)
    assert len(windows) == 11
    for name, window in windows.items():
        assert window.shape == (length,), name
        assert window.dtype == torch.float64, name
        # sym=True is the default: the window reads the same in both directions.
        assert torch.allclose(window, window.flip(0), atol=1e-12), name
        # The flat-top coefficients sum to 1 only to 9 digits.
        assert float(window.max()) <= 1 + 1e-6, name


def test_window_spectra_trade_offs():
    rows = {row["window"]: row for row in topic.signal_windows(length=64)["table"]}
    assert len(rows) == 11
    # Textbook values: Hann has a 4-bin main lobe and -31.5 dB side lobes,
    # Hamming lowers the side lobes to about -42 dB, Blackman to about -58 dB.
    assert rows["hann"]["main lobe width (bins)"] == pytest.approx(4.0, abs=0.1)
    assert rows["hann"]["highest side lobe (dB)"] == pytest.approx(-31.5, abs=0.5)
    assert rows["hamming"]["highest side lobe (dB)"] == pytest.approx(-42.5, abs=1.0)
    assert rows["blackman"]["highest side lobe (dB)"] == pytest.approx(-58.1, abs=0.5)
    # Lower side lobes cost a wider main lobe.
    assert rows["blackman"]["main lobe width (bins)"] > rows["hann"]["main lobe width (bins)"]
    # The coherent gain of Hann is its mean, 1/2 (up to the symmetric endpoints).
    assert rows["hann"]["coherent gain"] == pytest.approx(0.5, abs=0.01)


def test_special_gallery_covers_every_family():
    choices = topic.special_gallery()["choices"]
    for family in choices:
        out = topic.special_gallery(family=family, points=11)
        assert out["family"] == family
        for name, curve in out["curves"].items():
            assert curve.shape == (11,), name
            assert curve.dtype == torch.float64, name
    with pytest.raises(ValueError):
        topic.special_gallery(family="no such family")


def test_known_special_values():
    sp = torch.special
    d = torch.float64
    assert float(sp.erf(torch.tensor(0.0, dtype=d))) == 0.0
    assert float(sp.ndtr(torch.tensor(0.0, dtype=d))) == 0.5
    assert float(sp.ndtri(torch.tensor(0.975, dtype=d))) == pytest.approx(1.959964, abs=1e-6)
    assert float(sp.gammaln(torch.tensor(0.5, dtype=d))) == pytest.approx(
        math.log(math.sqrt(math.pi))
    )
    assert float(sp.digamma(torch.tensor(1.0, dtype=d))) == pytest.approx(-0.5772156649)
    assert float(sp.bessel_j0(torch.tensor(0.0, dtype=d))) == 1.0
    # The first zero of J0.
    assert abs(float(sp.bessel_j0(torch.tensor(2.404825557695773, dtype=d)))) < 1e-12
    assert float(sp.i0(torch.tensor(0.0, dtype=d))) == 1.0
    assert float(sp.zeta(torch.tensor(4.0, dtype=d), torch.tensor(1.0, dtype=d))) == (
        pytest.approx(math.pi**4 / 90)
    )
    assert float(sp.expit(torch.tensor(0.0))) == 0.5


def test_polynomials():
    out = topic.polynomials(family="chebyshev_polynomial_t", max_degree=4)
    assert list(out["curves"]) == [f"n = {n}" for n in range(5)]
    assert out["T_n(cos θ) == cos(n θ)"] is True
    x = out["x"]
    assert torch.allclose(out["curves"]["n = 2"], 2 * x**2 - 1)
    legendre = topic.polynomials(family="legendre_polynomial_p", max_degree=2)
    assert torch.allclose(legendre["curves"]["n = 2"], (3 * legendre["x"] ** 2 - 1) / 2)
    hermite = topic.polynomials(family="hermite_polynomial_he", max_degree=3)
    assert torch.allclose(hermite["curves"]["n = 3"], hermite["x"] ** 3 - 3 * hermite["x"])
    assert len(out["choices"]) == 12


def test_naive_formulas_break_where_special_ones_do_not():
    rows = topic.special_numerics()
    for row in rows:
        good, naive = row["special function"], row["naive formula"]
        assert math.isfinite(good), row["comparison"]
        # The naive column is either not finite or has lost all its digits.
        assert not math.isfinite(naive) or naive == 0.0 or abs(naive - good) > 1e-3 * abs(good), (
            row["comparison"]
        )
    by_name = {row["comparison"]: row for row in rows}
    assert by_name["log1p(1e-10)  vs  log(1 + 1e-10)"]["naive formula"] == 0.0
    assert by_name["logsumexp([0, 1000])  vs  log(sum(exp(...)))"]["special function"] == 1000.0
    assert by_name["gammaln(40)  vs  log(1 * 2 * ... * 39)"]["special function"] == (
        pytest.approx(math.lgamma(40), rel=1e-6)
    )


def test_identities_hold():
    out = topic.special_identities()
    for name, value in out.items():
        if isinstance(value, bool):
            assert value is True, name
    assert out["entr(0) == 0 and entr(-1) == -inf"] == (0.0, -math.inf)
    assert out["airy_ai(0) == 0.355028..."] == pytest.approx(0.355028)
    # Round half to even, like Python's round.
    assert out["round([0.5, 1.5, 2.5])"] == [0.0, 2.0, 2.0]
