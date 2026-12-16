import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchaudio/05 · Multi-channel processing and metrics",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchaudio import t05_multichannel as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo):
    bf_interferer = mo.ui.slider(
        -10.0, 20.0, value=0.0, step=1.0, label="interferer level (dB)", show_value=True
    )
    bf_diffuse = mo.ui.slider(
        -40.0, 0.0, value=-25.0, step=1.0, label="diffuse noise (dB)", show_value=True
    )
    bf_floor = mo.ui.slider(
        0.0, 0.45, value=0.0, step=0.05, label="mask floor (blur)", show_value=True
    )
    bf_button = gui.run_button("Beamform")
    mo.hstack([bf_interferer, bf_diffuse, bf_floor, bf_button], justify="start", gap=2)
    return bf_button, bf_diffuse, bf_floor, bf_interferer


@app.cell
def _(
    Unavailable,
    bf_button,
    bf_diffuse,
    bf_floor,
    bf_interferer,
    gui,
    mo,
    topic,
    viz,
):
    _b = (
        gui.run(
            topic.beamforming,
            interferer_db=bf_interferer.value,
            diffuse_db=bf_diffuse.value,
            mask_floor=bf_floor.value,
        )
        if bf_button.value
        else None
    )
    gui.demo(
        topic.beamforming,
        mo.md("*Press Beamform (about a second: eight beamformers, 22 inverse STFTs).*")
        if _b is None
        else _b
        if isinstance(_b, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        {r["method"]: r["gain over mic 0 (dB)"] for r in _b["rows"]},
                        ylabel="SNR gain (dB)",
                        title=f"input SNR at mic 0: {_b['input SNR at mic 0 (dB)']} dB",
                        horizontal=True,
                    )
                ),
                gui.figure(viz.eco_media.spectrograms(_b["masks"], columns=2, cmap="viridis")),
                mo.hstack(
                    [
                        mo.vstack([mo.md(f"`{_k}`"), mo.audio(_v.numpy(), rate=topic.RATE)])
                        for _k, _v in _b["waves"].items()
                    ],
                    justify="start",
                ),
                gui.table(_b["rows"]),
                gui.facts(_b["facts"]),
            ]
        ),
        note="Raise the mask floor to see which methods tolerate poor masks.",
    )


@app.cell
def _(mo):
    ed_ref = mo.ui.text(value="the cat sat on the mat", label="reference")
    ed_hyp = mo.ui.text(value="the cat sit on mat", label="hypothesis")
    mo.hstack([ed_ref, ed_hyp], justify="start", gap=2)
    return ed_hyp, ed_ref


@app.cell
def _(ed_hyp, ed_ref, gui, topic):
    gui.demo(
        topic.edit_distances,
        gui.facts(gui.run(topic.edit_distances, reference=ed_ref.value, hypothesis=ed_hyp.value)),
    )


@app.cell
def _(mo):
    fd_shift = mo.ui.slider(0.0, 2.0, value=1.0, step=0.1, label="mean shift", show_value=True)
    fd_scale = mo.ui.slider(0.2, 3.0, value=1.0, step=0.1, label="scale", show_value=True)
    fd_samples = mo.ui.slider(50, 5000, value=2000, step=50, label="samples", show_value=True)
    mo.hstack([fd_shift, fd_scale, fd_samples], justify="start", gap=2)
    return fd_samples, fd_scale, fd_shift


@app.cell
def _(Unavailable, fd_samples, fd_scale, fd_shift, gui, mo, topic, viz):
    _f = gui.run(
        topic.frechet, shift=fd_shift.value, scale=fd_scale.value, samples=fd_samples.value
    )
    gui.demo(
        topic.frechet,
        _f
        if isinstance(_f, Unavailable)
        else mo.hstack(
            [
                gui.figure(
                    viz.line_chart(
                        {"frechet_distance": _f["curve"]},
                        x=_f["curve shifts"].tolist(),
                        xlabel="mean shift per dimension",
                        ylabel="distance",
                        title="Grows with the squared shift",
                    )
                ),
                gui.facts({k: v for k, v in _f.items() if not k.startswith("curve")}),
            ],
            align="start",
        ),
        note="With few samples even identical distributions are measurably apart.",
    )


if __name__ == "__main__":
    app.run()
