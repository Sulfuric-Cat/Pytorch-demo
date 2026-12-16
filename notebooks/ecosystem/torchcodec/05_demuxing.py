import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchcodec/05 · Demuxing and packet-level decoding",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchcodec import t05_demuxing as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    pk_frames = mo.ui.slider(12, 120, value=48, step=12, label="frames", show_value=True)
    pk_gop = mo.ui.slider(1, 48, value=12, label="keyframe every", show_value=True)
    mo.hstack([pk_frames, pk_gop], justify="start", gap=2)
    return pk_frames, pk_gop


@app.cell
def _(Unavailable, gui, mo, pk_frames, pk_gop, topic, viz):
    _p = gui.run(topic.packets, frames=pk_frames.value, keyframe_every=pk_gop.value)
    if isinstance(_p, Unavailable):
        _out = _p
    else:
        _rows = _p["rows"]
        _out = mo.vstack(
            [
                gui.figure(viz.eco_media.packet_sizes(_rows, x="pts (s)", y="size (bytes)")),
                gui.figure(
                    viz.eco_media.series_panels(
                        [
                            {
                                "x": [r["decode order"] for r in _rows],
                                "series": {
                                    "pts": [r["pts"] for r in _rows],
                                    "dts": [r["dts"] for r in _rows],
                                },
                                "title": "timestamps in the order the packets arrive",
                                "xlabel": "decode order",
                                "ylabel": "time-base units",
                            }
                        ],
                        columns=1,
                        height=2.8,
                    )
                ),
                gui.table(_rows),
                mo.hstack(
                    [gui.facts(_p["container"]), gui.table(_p["codec parameters"])],
                    align="start",
                ),
            ]
        )
    gui.demo(
        topic.packets,
        _out,
        note="dts climbs steadily; pts zigzags because B-frames are sent after the later frame they refer to.",
    )


@app.cell
def _(Unavailable, gui, mo, topic, viz):
    _d = gui.run(topic.decode_packets)
    gui.demo(
        topic.decode_packets,
        _d
        if isinstance(_d, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.heatmap_grid(_d["planes"], columns=3)),
                mo.hstack([gui.facts(_d["facts"]), gui.facts(_d["raw frame 5"])], align="start"),
                gui.table(_d["timeline"]),
            ]
        ),
        note="The three planes of one RawFrame: chroma (U, V) has a quarter of the samples of luma (Y).",
    )


@app.cell
def _(mo):
    sk_target = mo.ui.slider(0.0, 1.99, value=1.3, step=0.01, label="target (s)", show_value=True)
    sk_gop = mo.ui.slider(1, 48, value=12, label="keyframe every", show_value=True)
    mo.hstack([sk_target, sk_gop], justify="start", gap=2)
    return sk_gop, sk_target


@app.cell
def _(Unavailable, gui, mo, sk_gop, sk_target, topic, viz):
    _s = gui.run(topic.exact_seek, target=sk_target.value, keyframe_every=sk_gop.value)
    gui.demo(
        topic.exact_seek,
        _s
        if isinstance(_s, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.eco_media.frame_timeline(_s["timeline"], _s["duration"])),
                mo.hstack(
                    [
                        gui.figure(viz.image_grid(_s["frame"][None], columns=1)),
                        gui.facts(_s["facts"]),
                    ],
                    align="start",
                ),
            ]
        ),
        note="Move the target just before and just after a keyframe and watch the number of dropped frames.",
    )


@app.cell
def _(mo):
    av_rate = mo.ui.dropdown(
        {"8000": 8000, "16000": 16000, "22050": 22050}, value="8000", label="sample_rate"
    )
    av_channels = mo.ui.dropdown({"1": 1, "2": 2}, value="1", label="num_channels")
    mo.hstack([av_rate, av_channels], justify="start", gap=2)
    return av_channels, av_rate


@app.cell
def _(Unavailable, av_channels, av_rate, gui, mo, topic, viz):
    _a = gui.run(topic.audio_and_video, sample_rate=av_rate.value, num_channels=av_channels.value)
    gui.demo(
        topic.audio_and_video,
        _a
        if isinstance(_a, Unavailable)
        else mo.vstack(
            [
                mo.md(f"**Packet order** (V video, A audio): `{_a['interleaving']}`"),
                gui.figure(
                    viz.eco_media.waveforms(
                        {"converted audio": _a["samples"]}, _a["sample_rate"], seconds=(0.0, 0.02)
                    )
                ),
                mo.audio(_a["samples"].numpy(), rate=_a["sample_rate"]),
                mo.hstack(
                    [gui.facts(_a["facts"]), gui.table(_a["audio codec parameters"])],
                    align="start",
                ),
            ]
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.portable_packets, gui.facts(gui.run(topic.portable_packets)))


if __name__ == "__main__":
    app.run()
