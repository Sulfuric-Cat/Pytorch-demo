import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchcodec/02 · Audio decoding and encoding",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchcodec import t02_audio as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo):
    fmt_button = gui.run_button("Encode in every format")
    fmt_rate = mo.ui.dropdown(
        {"8000 Hz": 8000, "16000 Hz": 16000, "44100 Hz": 44100, "48000 Hz": 48000},
        value="16000 Hz",
        label="input sample rate",
    )
    mo.hstack([fmt_rate, fmt_button], justify="start", gap=2)
    return fmt_button, fmt_rate


@app.cell
def _(Unavailable, fmt_button, fmt_rate, gui, mo, topic, viz):
    _f = gui.run(topic.formats, sample_rate=fmt_rate.value) if fmt_button.value else None
    if _f is None:
        _out = mo.md("*Press the button: encoding nine formats takes a few seconds.*")
    elif isinstance(_f, Unavailable):
        _out = _f
    else:
        _ok = [r for r in _f["rows"] if "bytes" in r]
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_media.waveforms(
                        {"input: chirp (left) and chord (right)": _f["signal"]},
                        _f["sample_rate"],
                        seconds=(0.0, 0.05),
                    )
                ),
                mo.hstack(
                    [
                        gui.figure(
                            viz.bar_chart(
                                {r["format"]: r["bytes"] for r in _ok},
                                ylabel="bytes",
                                title="encoded size (2 s, stereo)",
                                logy=True,
                            )
                        ),
                        gui.figure(
                            viz.bar_chart(
                                {r["format"]: min(r["SNR (dB)"], 150.0) for r in _ok},
                                ylabel="dB (inf shown as 150)",
                                title="round-trip SNR",
                            )
                        ),
                    ]
                ),
                gui.table(_f["rows"]),
                mo.md("**Listen** (each player plays the encoded file itself)"),
                mo.hstack(
                    [
                        mo.vstack([mo.md(f"`{_name}`"), mo.audio(bytes(_data.numpy()))])
                        for _name, _data in _f["encoded"].items()
                    ],
                    wrap=True,
                    justify="start",
                ),
            ]
        )
    gui.demo(
        topic.formats,
        _out,
        note="`lag` is the encoder delay found by cross-correlation; raw AAC (adts) keeps its 1024 priming samples, AAC in MP4 trims them.",
    )


@app.cell
def _(gui, mo):
    br_format = mo.ui.dropdown(["mp3", "ogg", "opus", "adts"], value="mp3", label="format")
    br_button = gui.run_button("Encode at every bit rate")
    mo.hstack([br_format, br_button], justify="start", gap=2)
    return br_button, br_format


@app.cell
def _(Unavailable, br_button, br_format, gui, mo, topic, viz):
    _b = gui.run(topic.bit_rates, fmt=br_format.value) if br_button.value else None
    if _b is None:
        _out = mo.md("*Press the button: eight encodes and decodes.*")
    elif isinstance(_b, Unavailable):
        _out = _b
    else:
        _ok = [r for r in _b["rows"] if "bytes" in r]
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_media.tradeoff(
                        {_b["format"]: ([r["bytes"] for r in _ok], [r["SNR (dB)"] for r in _ok])},
                        xlabel="file size (bytes)",
                        ylabel="SNR (dB)",
                        labels={_b["format"]: [f"{r['bit_rate asked'] // 1000}k" for r in _ok]},
                        logx=True,
                    )
                ),
                gui.figure(
                    viz.eco_media.spectrograms(
                        _b["spectrograms"], extent=_b["extent"], columns=3, vmin=-80
                    )
                ),
                mo.hstack(
                    [
                        mo.vstack([mo.md(f"`{_name}`"), mo.audio(bytes(_data.numpy()))])
                        for _name, _data in _b["audio"].items()
                    ],
                    justify="start",
                ),
                gui.table(_b["rows"]),
            ]
        )
    gui.demo(
        topic.bit_rates,
        _out,
        note="Points are labelled with the bit rate asked for. Compare the high frequencies of the chirp in the spectrograms.",
    )


@app.cell
def _(mo):
    rg_range = mo.ui.range_slider(
        0.0, 2.0, value=[0.5, 0.75], step=0.05, label="range (s)", show_value=True
    )
    rg_range
    return (rg_range,)


@app.cell
def _(Unavailable, gui, mo, rg_range, topic, viz):
    _r = gui.run(
        topic.ranges, start=rg_range.value[0], stop=max(rg_range.value[1], rg_range.value[0] + 0.05)
    )
    gui.demo(
        topic.ranges,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_media.waveforms(
                        {"the decoded range": _r["part"][:, :400]},
                        16000,
                        title=f"first 400 samples after {_r['start']} s",
                    )
                ),
                gui.facts(_r["facts"]),
                mo.accordion(
                    {
                        "AudioStreamMetadata (every field)": gui.table(_r["metadata"]),
                        "Named fields": gui.facts(_r["named fields"]),
                    }
                ),
            ]
        ),
    )


@app.cell
def _(mo):
    cv_rate = mo.ui.dropdown(
        {"4000 Hz": 4000, "8000 Hz": 8000, "11025 Hz": 11025, "22050 Hz": 22050, "48000 Hz": 48000},
        value="8000 Hz",
        label="decode at",
    )
    cv_channels = mo.ui.dropdown({"1": 1, "2": 2, "3": 3}, value="1", label="channels")
    mo.hstack([cv_rate, cv_channels], justify="start", gap=2)
    return cv_channels, cv_rate


@app.cell
def _(Unavailable, cv_channels, cv_rate, gui, mo, topic, viz):
    _c = gui.run(topic.convert, sample_rate=cv_rate.value, num_channels=cv_channels.value)
    gui.demo(
        topic.convert,
        _c
        if isinstance(_c, Unavailable)
        else mo.vstack(
            [
                mo.hstack(
                    [
                        gui.figure(
                            viz.eco_media.spectrograms(
                                {"before: 16000 Hz, left channel": _c["spectrogram before"]},
                                extent=(0.0, 2.0, 0.0, 8000.0),
                                columns=1,
                                vmin=-80,
                            )
                        ),
                        gui.figure(
                            viz.eco_media.spectrograms(
                                {
                                    f"after: {_c['sample_rate']} Hz, channel 0": _c[
                                        "spectrogram after"
                                    ]
                                },
                                extent=(0.0, 2.0, 0.0, _c["sample_rate"] / 2),
                                columns=1,
                                vmin=-80,
                            )
                        ),
                    ]
                ),
                mo.hstack(
                    [
                        mo.audio(_c["original"].numpy(), rate=16000),
                        mo.audio(_c["converted"].numpy(), rate=_c["sample_rate"]),
                    ],
                    justify="start",
                ),
                gui.facts(_c["facts"]),
            ]
        ),
        note="The right spectrogram's axis ends at the new Nyquist frequency.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.destinations, gui.facts(gui.run(topic.destinations)))


if __name__ == "__main__":
    app.run()
