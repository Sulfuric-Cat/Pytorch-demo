import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/06 · FFT, signal windows and special functions",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t06_spectral_special as topic

    return gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    f1 = mo.ui.slider(1.0, 60.0, step=0.25, value=5.0, label="f1 (Hz)", show_value=True)
    f2 = mo.ui.slider(1.0, 60.0, step=0.25, value=12.0, label="f2 (Hz)", show_value=True)
    amplitude2 = mo.ui.slider(0.0, 2.0, step=0.1, value=0.5, label="amplitude of f2", show_value=True)
    noise = mo.ui.slider(0.0, 2.0, step=0.1, value=0.2, label="noise", show_value=True)
    mo.hstack([f1, f2, amplitude2, noise], justify="start", gap=2)
    return amplitude2, f1, f2, noise


@app.cell
def _(amplitude2, f1, f2, gui, mo, noise, topic, viz):
    _s = gui.run(
        topic.spectrum, f1=f1.value, f2=f2.value, amplitude2=amplitude2.value, noise=noise.value
    )
    gui.demo(
        topic.spectrum,
        mo.vstack(
            [
                gui.figure(
                    viz.tensors.line_panels(
                        [
                            {
                                "x": _s["time"],
                                "series": {"signal": _s["signal"]},
                                "xlabel": "time (s)",
                                "title": "in time",
                            },
                            {
                                "x": _s["frequency"],
                                "series": {"|rfft| / (n / 2)": _s["amplitude"]},
                                "xlabel": "frequency (Hz)",
                                "ylabel": "amplitude",
                                "title": "in frequency",
                            },
                        ]
                    )
                ),
                gui.facts({_k: _v for _k, _v in _s.items() if not hasattr(_v, "shape")}),
            ]
        ),
        note=(
            "Bins are 0.5 Hz apart. Set f1 to 5.25 Hz, between two bins, and its spike turns "
            "into a smear: spectral leakage, the reason windows exist."
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.fft_family,
        gui.table(gui.run(topic.fft_family)),
        note="Every pair inverts to rounding error. Note which outputs are shorter along the last dim.",
    )


@app.cell
def _(mo):
    bins_n = mo.ui.slider(4, 12, value=8, label="n", show_value=True)
    bins_n
    return (bins_n,)


@app.cell
def _(bins_n, gui, topic):
    gui.demo(
        topic.frequency_bins,
        gui.facts(gui.run(topic.frequency_bins, n=bins_n.value, sample_rate=float(bins_n.value))),
        note="The sample rate is set equal to n here, so the bins are whole numbers of Hz.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.norm_conventions, gui.table(gui.run(topic.norm_conventions)))


@app.cell
def _(mo):
    cutoff = mo.ui.slider(0.02, 0.5, step=0.02, value=0.12, label="cutoff (cycles/pixel)", show_value=True)
    filter_kind = mo.ui.dropdown(["low-pass", "high-pass"], value="low-pass", label="filter")
    mo.hstack([cutoff, filter_kind], justify="start", gap=2)
    return cutoff, filter_kind


@app.cell
def _(cutoff, filter_kind, gui, mo, topic, viz):
    _i = gui.run(topic.image_filter, cutoff=cutoff.value, kind=filter_kind.value)
    gui.demo(
        topic.image_filter,
        mo.vstack(
            [
                gui.figure(
                    viz.tensors.image_panels(
                        {
                            "image": _i["image"],
                            "log(1 + |fft2|), shifted": _i["log spectrum (shifted)"],
                            "mask, shifted (white = kept)": _i["mask (shifted)"],
                            "filtered": _i["filtered"],
                        },
                        cmaps={"log(1 + |fft2|), shifted": "viridis"},
                        share=("image", "filtered") if filter_kind.value == "low-pass" else (),
                    )
                ),
                gui.facts({_k: _v for _k, _v in _i.items() if not hasattr(_v, "shape")}),
            ]
        ),
        note=(
            "Low-pass with a small cutoff removes the stripes first, then softens the square's "
            "edges. High-pass keeps exactly those and drops the soft blob."
        ),
    )


@app.cell
def _(mo):
    n_fft = mo.ui.dropdown({"32": 32, "64": 64, "128": 128, "256": 256, "512": 512}, value="128", label="n_fft")
    overlap = mo.ui.dropdown(
        {
            "n_fft / 8": 8,
            "n_fft / 4": 4,
            "n_fft / 2": 2,
            "n_fft (no overlap)": 1,
        },
        value="n_fft / 4",
        label="hop_length",
    )
    mo.hstack([n_fft, overlap], justify="start", gap=2)
    return n_fft, overlap


@app.cell
def _(gui, mo, n_fft, overlap, topic, viz):
    _g = gui.run(topic.spectrogram, n_fft=n_fft.value, hop_length=n_fft.value // overlap.value)
    gui.demo(
        topic.spectrogram,
        mo.vstack(
            [
                gui.figure(viz.tensors.spectrogram_figure(_g)),
                gui.facts({_k: _v for _k, _v in _g.items() if not hasattr(_v, "shape")}),
            ]
        ),
        note=(
            "The rising line is the chirp, the level line the 120 Hz tone, the vertical streak "
            "the click. Small `n_fft`: sharp click, thick lines. Large `n_fft`: thin lines, "
            "smeared click. With no overlap, `istft` can no longer invert."
        ),
    )


@app.cell
def _(mo):
    window_length = mo.ui.slider(8, 128, step=8, value=32, label="length", show_value=True)
    window_beta = mo.ui.slider(0.0, 20.0, step=1.0, value=12.0, label="kaiser beta", show_value=True)
    mo.hstack([window_length, window_beta], justify="start", gap=2)
    return window_beta, window_length


@app.cell
def _(gui, mo, topic, viz, window_beta, window_length):
    _w = gui.run(topic.window_functions, length=window_length.value, beta=window_beta.value)
    gui.demo(
        topic.window_functions,
        mo.vstack(
            [
                gui.figure(
                    viz.tensors.line_panels(
                        [{"series": _w["windows"], "xlabel": "sample", "markers": True}],
                        columns=1,
                        height=3.0,
                    )
                ),
                gui.facts({_k: _v for _k, _v in _w.items() if _k not in ("windows",)}),
            ]
        ),
    )


@app.cell
def _(mo):
    shown = mo.ui.multiselect(
        [
            "bartlett",
            "blackman",
            "cosine",
            "exponential",
            "gaussian",
            "general_cosine",
            "general_hamming",
            "hamming",
            "hann",
            "kaiser",
            "nuttall",
        ],
        value=["hann", "hamming", "blackman", "kaiser"],
        label="windows to overlay",
    )
    sw_length = mo.ui.slider(16, 256, step=16, value=64, label="length", show_value=True)
    sw_beta = mo.ui.slider(0.0, 20.0, step=1.0, value=12.0, label="kaiser beta", show_value=True)
    sw_std = mo.ui.slider(0.05, 0.4, step=0.05, value=0.15, label="gaussian std / length", show_value=True)
    mo.hstack([shown, sw_length, sw_beta, sw_std], justify="start", gap=2)
    return shown, sw_beta, sw_length, sw_std


@app.cell
def _(gui, mo, shown, sw_beta, sw_length, sw_std, topic, viz):
    _sw = gui.run(
        topic.signal_windows, length=sw_length.value, beta=sw_beta.value, std=sw_std.value
    )
    _pick = [_name for _name in _sw["windows"] if _name in shown.value] or ["hann"]
    gui.demo(
        topic.signal_windows,
        mo.vstack(
            [
                gui.figure(
                    viz.tensors.line_panels(
                        [
                            {
                                "series": {_name: _sw["windows"][_name] for _name in _pick},
                                "xlabel": "sample",
                                "title": "window",
                            },
                            {
                                "x": _sw["bins"],
                                "series": {_name: _sw["spectra (dB)"][_name] for _name in _pick},
                                "xlabel": "frequency (FFT bins)",
                                "ylabel": "dB below the peak",
                                "title": "its spectrum",
                                "xlim": (0, 16),
                                "ylim": (-140, 5),
                            },
                        ]
                    )
                ),
                gui.table(_sw["table"]),
                mo.accordion(
                    {
                        "All eleven windows": gui.figure(
                            viz.tensors.curve_grid(
                                gui.to_index(_sw["windows"]), _sw["windows"], xlabel="sample"
                            )
                        )
                        if False
                        else gui.code(topic.all_windows)
                    }
                ),
            ]
        ),
        note=(
            "Left: the window. Right: what a single pure tone looks like after windowing. A "
            "narrow main lobe separates close tones; low side lobes keep a loud tone from "
            "burying a quiet one. No window is best at both."
        ),
    )


@app.cell
def _(mo, topic):
    special_family = mo.ui.dropdown(
        topic.special_gallery()["choices"],
        value="error functions and the normal distribution",
        label="family",
    )
    special_family
    return (special_family,)


@app.cell
def _(gui, mo, special_family, topic, viz):
    _sg = gui.run(topic.special_gallery, family=special_family.value)
    gui.demo(
        topic.special_gallery,
        mo.vstack(
            [
                gui.figure(viz.tensors.curve_grid(_sg["x"], _sg["curves"])),
                mo.accordion({"The functions in every family": gui.code(topic.special_families)}),
            ]
        ),
        note="Gaps are where a function is undefined. Axes are clipped near poles.",
    )


@app.cell
def _(mo, topic):
    poly_family = mo.ui.dropdown(
        topic.polynomials()["choices"], value="chebyshev_polynomial_t", label="polynomial"
    )
    max_degree = mo.ui.slider(0, 6, value=4, label="highest degree", show_value=True)
    mo.hstack([poly_family, max_degree], justify="start", gap=2)
    return max_degree, poly_family


@app.cell
def _(gui, max_degree, poly_family, topic, viz):
    _p = gui.run(topic.polynomials, family=poly_family.value, max_degree=max_degree.value)
    gui.demo(
        topic.polynomials,
        gui.figure(
            viz.tensors.line_panels(
                [
                    {
                        "x": _p["x"],
                        "series": _p["curves"],
                        "xlabel": "x",
                        "title": f"torch.special.{_p['family']}(x, n)",
                    }
                ],
                columns=1,
                height=3.4,
            )
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.special_numerics,
        gui.table(gui.run(topic.special_numerics)),
        note="Computed in float32. Each row is the same quantity twice; the naive column breaks.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.special_identities, gui.facts(gui.run(topic.special_identities)))


if __name__ == "__main__":
    app.run()
