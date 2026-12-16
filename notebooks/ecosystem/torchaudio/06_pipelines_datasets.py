import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchaudio/06 · Pipelines and datasets",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchaudio import t06_pipelines_datasets as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, topic):
    gui.demo(topic.bundle_catalog, gui.table(gui.run(topic.bundle_catalog), page_size=40))


@app.cell
def _(gui, mo):
    sq_download = mo.ui.switch(label="download (30 MB)", value=False)
    sq_snr = mo.ui.slider(-5.0, 30.0, value=5.0, step=1.0, label="SNR (dB)", show_value=True)
    sq_button = gui.run_button("Run SQUIM")
    mo.hstack([sq_download, sq_snr, sq_button], justify="start", gap=2)
    return sq_button, sq_download, sq_snr


@app.cell
def _(Unavailable, gui, mo, sq_button, sq_download, sq_snr, topic):
    if not sq_button.value:
        _out = mo.md("*Switch on download and press the button.*")
    else:
        _s = gui.run(topic.squim, download=sq_download.value, snr_db=sq_snr.value)
        _out = (
            _s
            if isinstance(_s, Unavailable)
            else mo.vstack(
                [
                    gui.table(_s["rows"]),
                    mo.hstack(
                        [
                            mo.vstack(
                                [mo.md(f"`{_k}`"), mo.audio(_v.numpy(), rate=_s["sample_rate"])]
                            )
                            for _k, _v in _s["waves"].items()
                        ],
                        justify="start",
                    ),
                ]
            )
        )
    gui.demo(topic.squim, _out)


@app.cell
def _(gui, mo):
    sep_download = mo.ui.switch(label="download (20 MB)", value=False)
    sep_button = gui.run_button("Separate")
    mo.hstack([sep_download, sep_button], justify="start", gap=2)
    return sep_button, sep_download


@app.cell
def _(Unavailable, gui, mo, sep_button, sep_download, topic, viz):
    if not sep_button.value:
        _out = mo.md("*Switch on download and press the button.*")
    else:
        _r = gui.run(topic.separate, download=sep_download.value)
        _out = (
            _r
            if isinstance(_r, Unavailable)
            else mo.vstack(
                [
                    gui.figure(viz.eco_media.waveforms(_r["waves"], _r["sample_rate"])),
                    mo.hstack(
                        [
                            mo.vstack(
                                [mo.md(f"`{_k}`"), mo.audio(_v.numpy(), rate=_r["sample_rate"])]
                            )
                            for _k, _v in _r["waves"].items()
                        ],
                        justify="start",
                    ),
                    gui.table(_r["rows"]),
                ]
            )
        )
    gui.demo(topic.separate, _out)


@app.cell
def _(gui, topic):
    gui.demo(topic.dataset_catalog, gui.table(gui.run(topic.dataset_catalog), page_size=25))


@app.cell
def _(gui, mo):
    yn_download = mo.ui.switch(label="download (4.7 MB into data/torchaudio/)", value=False)
    yn_index = mo.ui.slider(0, 59, value=0, label="item", show_value=True)
    yn_button = gui.run_button("Load")
    mo.hstack([yn_download, yn_index, yn_button], justify="start", gap=2)
    return yn_button, yn_download, yn_index


@app.cell
def _(Unavailable, gui, mo, topic, viz, yn_button, yn_download, yn_index):
    if not yn_button.value:
        _out = mo.md("*Press Load (switch on download the first time).*")
    else:
        _y = gui.run(topic.yesno, download=yn_download.value, index=yn_index.value)
        _out = (
            _y
            if isinstance(_y, Unavailable)
            else mo.vstack(
                [
                    gui.figure(
                        viz.eco_media.waveforms(
                            {f"labels {_y['labels']} (1 = yes)": _y["waveform"]}, _y["sample_rate"]
                        )
                    ),
                    mo.audio(_y["waveform"].numpy(), rate=_y["sample_rate"]),
                    gui.facts({k: v for k, v in _y.items() if k != "waveform"}),
                ]
            )
        )
    gui.demo(topic.yesno, _out)


if __name__ == "__main__":
    app.run()
