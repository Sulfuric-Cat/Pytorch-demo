import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchaudio/01 · Waveforms, I/O bridge and resampling",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchaudio import t01_waveforms as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(Unavailable, gui, mo, topic):
    _io = gui.run(topic.io_bridge)
    gui.demo(
        topic.io_bridge,
        _io
        if isinstance(_io, Unavailable)
        else mo.vstack(
            [
                gui.table(_io["rows"]),
                gui.facts(_io["facts"]),
                mo.md(
                    "**Warnings raised by legacy arguments**\n\n"
                    + "\n".join(f"- {w}" for w in _io["warnings"])
                ),
            ]
        ),
    )


@app.cell
def _(mo):
    rs_rate = mo.ui.slider(
        2000, 16000, value=6000, step=1000, label="new rate (Hz)", show_value=True
    )
    rs_width = mo.ui.slider(1, 32, value=6, label="lowpass_filter_width", show_value=True)
    rs_rolloff = mo.ui.slider(0.5, 1.0, value=0.99, step=0.01, label="rolloff", show_value=True)
    rs_method = mo.ui.dropdown(
        ["sinc_interp_hann", "sinc_interp_kaiser"], value="sinc_interp_hann", label="method"
    )
    mo.hstack([rs_rate, rs_width, rs_rolloff, rs_method], justify="start", gap=2, wrap=True)
    return rs_method, rs_rate, rs_rolloff, rs_width


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    rs_method,
    rs_rate,
    rs_rolloff,
    rs_width,
    topic,
    viz,
):
    _r = gui.run(
        topic.resampling,
        new_rate=rs_rate.value,
        lowpass_filter_width=rs_width.value,
        rolloff=rs_rolloff.value,
        method=rs_method.value,
    )
    gui.demo(
        topic.resampling,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                mo.hstack(
                    [
                        gui.figure(
                            viz.eco_media.spectrograms(
                                {"input at 16000 Hz": _r["input"]},
                                extent=(0, 1, 0, 8000),
                                columns=1,
                                vmin=-80,
                            )
                        ),
                        gui.figure(
                            viz.eco_media.spectrograms(
                                {k: _r[k] for k in ("resample()", "naive interpolation")},
                                extent=(0, 1, 0, _r["new_rate"] / 2),
                                columns=2,
                                vmin=-80,
                            )
                        ),
                    ],
                    widths=[1, 2],
                ),
                mo.hstack(
                    [
                        mo.vstack([mo.md(f"`{_k}`"), mo.audio(_v.numpy(), rate=_r["new_rate"])])
                        for _k, _v in _r["waves"].items()
                    ],
                    justify="start",
                ),
                gui.facts(_r["facts"]),
            ]
        ),
        note="The input sweeps up to 7.7 kHz. In the naive output, the part above the new Nyquist folds back down as a falling sweep.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.resample_transform, gui.facts(gui.run(topic.resample_transform)))


@app.cell
def _(mo):
    mu_channels = mo.ui.slider(
        4, 1024, value=256, step=4, label="quantization_channels", show_value=True
    )
    mu_channels
    return (mu_channels,)


@app.cell
def _(Unavailable, gui, mo, mu_channels, topic, viz):
    _m = gui.run(topic.mu_law, quantization_channels=mu_channels.value)
    gui.demo(
        topic.mu_law,
        _m
        if isinstance(_m, Unavailable)
        else mo.hstack(
            [
                gui.figure(
                    viz.line_chart(
                        {
                            "mu-law encode then decode": _m["curve"],
                            "linear quantization": _m["linear curve"],
                        },
                        x=_m["curve x"].tolist(),
                        xlabel="input value",
                        ylabel="value after quantizing",
                        title="Mu-law has fine steps near zero, coarse ones near full scale",
                    )
                ),
                gui.facts(_m["facts"]),
            ],
            align="start",
        ),
        note="Try 16 channels: the staircases become visible.",
    )


@app.cell
def _(mo):
    lv_gain = mo.ui.slider(-40.0, 12.0, value=-6.0, step=1.0, label="gain (dB)", show_value=True)
    lv_top = mo.ui.slider(10.0, 120.0, value=60.0, step=10.0, label="top_db", show_value=True)
    mo.hstack([lv_gain, lv_top], justify="start", gap=2)
    return lv_gain, lv_top


@app.cell
def _(Unavailable, gui, lv_gain, lv_top, mo, topic, viz):
    _l = gui.run(topic.levels, gain_db=lv_gain.value, top_db=lv_top.value)
    gui.demo(
        topic.levels,
        _l
        if isinstance(_l, Unavailable)
        else mo.hstack(
            [
                gui.facts(_l["facts"]),
                gui.figure(
                    viz.line_chart(
                        _l["bands"],
                        x=[f * 1000 + 500 for f in range(8)],
                        xlabel="band centre (Hz)",
                        ylabel="share of energy (dB)",
                        title="Pre-emphasis tilts white noise towards high frequencies",
                    )
                ),
            ],
            align="start",
        ),
    )


if __name__ == "__main__":
    app.run()
