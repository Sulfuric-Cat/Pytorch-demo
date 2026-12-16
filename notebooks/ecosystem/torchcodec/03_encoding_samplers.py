import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchcodec/03 · Video encoding, clip samplers and decoder transforms",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchcodec import t03_encoding_samplers as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo, topic):
    crf_codec = mo.ui.dropdown(list(topic.CODECS), value="libx264", label="codec")
    crf_button = gui.run_button("Encode at every crf")
    mo.hstack([crf_codec, crf_button], justify="start", gap=2)
    return crf_button, crf_codec


@app.cell
def _(Unavailable, crf_button, crf_codec, gui, mo, topic, viz):
    if not crf_button.value:
        _out = mo.md("*Press the button to encode the clip 16 times (AV1 takes several seconds).*")
    else:
        _c = gui.run(topic.crf_sweep, codec=crf_codec.value)
        if isinstance(_c, Unavailable):
            _out = _c
        else:
            _curves = {
                _pf: (_v["bytes"], _v["PSNR (dB)"])
                for _pf, _v in _c["curves"].items()
                if _v["bytes"]
            }
            _labels = {_pf: [f"crf {x}" for x in _v["crf"]] for _pf, _v in _c["curves"].items()}
            _out = mo.vstack(
                [
                    gui.figure(
                        viz.eco_media.tradeoff(
                            _curves,
                            xlabel="encoded bytes (48 frames, 96 x 96)",
                            ylabel="PSNR (dB)",
                            labels=_labels,
                            logx=True,
                            title=f"{_c['codec']}: raw RGB would be {_c['raw bytes']} bytes",
                        )
                    ),
                    gui.figure(
                        viz.image_grid(
                            _c["original vs highest crf (frame 24)"],
                            columns=2,
                            titles=["original", "highest crf, yuv420p"],
                        )
                    ),
                    gui.table(
                        [
                            {"pixel format": _pf, **{k: str(v) for k, v in _v.items()}}
                            for _pf, _v in _c["curves"].items()
                        ]
                    ),
                ]
            )
    gui.demo(
        topic.crf_sweep,
        _out,
        note="Each point is one encode; lower crf is up and to the right. The yuv420p curve flattens: its color loss happens before coding.",
    )


@app.cell
def _(gui):
    eo_button = gui.run_button("Encode with every option")
    eo_button
    return (eo_button,)


@app.cell
def _(Unavailable, eo_button, gui, mo, topic):
    _e = gui.run(topic.encoder_options) if eo_button.value else None
    gui.demo(
        topic.encoder_options,
        mo.md("*Press the button: eleven encodes of a 48-frame clip.*")
        if _e is None
        else _e
        if isinstance(_e, Unavailable)
        else mo.vstack([gui.table(_e["rows"]), gui.facts(_e["destinations"])]),
        note="Same clip throughout. rgb24 through libx264rgb is the only truly lossless row (PSNR inf).",
    )


@app.cell
def _(gui, mo):
    ms_chunks = mo.ui.slider(1, 8, value=4, label="chunks", show_value=True)
    ms_frames = mo.ui.slider(1, 24, value=12, label="frames per chunk", show_value=True)
    ms_button = gui.run_button("Encode")
    mo.hstack([ms_chunks, ms_frames, ms_button], justify="start", gap=2)
    return ms_button, ms_chunks, ms_frames


@app.cell
def _(Unavailable, gui, mo, ms_button, ms_chunks, ms_frames, topic):
    _m = (
        gui.run(topic.multi_stream, chunks=ms_chunks.value, frames_per_chunk=ms_frames.value)
        if ms_button.value
        else None
    )
    gui.demo(
        topic.multi_stream,
        mo.md("*Press Encode to write the file.*")
        if _m is None
        else _m
        if isinstance(_m, Unavailable)
        else mo.vstack([gui.table(_m["streams"]), gui.facts(_m["facts"])]),
    )


@app.cell
def _(mo):
    smp_clips = mo.ui.slider(1, 6, value=3, label="num_clips", show_value=True)
    smp_frames = mo.ui.slider(1, 8, value=4, label="frames per clip", show_value=True)
    smp_index = mo.ui.slider(1, 12, value=2, label="frames between (index)", show_value=True)
    smp_seconds = mo.ui.slider(
        0.05, 1.0, value=0.25, step=0.05, label="seconds between frames", show_value=True
    )
    smp_starts = mo.ui.slider(
        0.25, 2.0, value=1.0, step=0.25, label="seconds between clip starts", show_value=True
    )
    smp_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack(
        [smp_clips, smp_frames, smp_index, smp_seconds, smp_starts, smp_seed],
        justify="start",
        gap=2,
        wrap=True,
    )
    return smp_clips, smp_frames, smp_index, smp_seconds, smp_seed, smp_starts


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    smp_clips,
    smp_frames,
    smp_index,
    smp_seconds,
    smp_seed,
    smp_starts,
    topic,
    viz,
):
    _s = gui.run(
        topic.clip_samplers,
        num_clips=smp_clips.value,
        frames_per_clip=smp_frames.value,
        index_spacing=smp_index.value,
        seconds_spacing=smp_seconds.value,
        seconds_between_clip_starts=smp_starts.value,
        seed=smp_seed.value,
    )
    gui.demo(
        topic.clip_samplers,
        _s
        if isinstance(_s, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.eco_media.clip_timeline(_s["pts"], _s["duration"])),
                mo.md("**First clip of clips_at_regular_indices**"),
                gui.figure(viz.image_grid(_s["first clip"], columns=8)),
                gui.facts(_s["shapes"]),
            ]
        ),
        note="A 4 s clip at 24 fps. The result is a FrameBatch of shape (clips, frames per clip, C, H, W).",
    )


@app.cell
def _(mo):
    pol_start = mo.ui.slider(0, 47, value=30, label="sampling_range_start", show_value=True)
    pol_spacing = mo.ui.slider(1, 12, value=6, label="frames between", show_value=True)
    mo.hstack([pol_start, pol_spacing], justify="start", gap=2)
    return pol_spacing, pol_start


@app.cell
def _(gui, pol_spacing, pol_start, topic):
    _p = gui.run(topic.policies, start=pol_start.value, spacing=pol_spacing.value)
    gui.demo(topic.policies, gui.table(_p["rows"]) if isinstance(_p, dict) else _p)


@app.cell
def _(gui, mo):
    tr_height = mo.ui.slider(16, 96, value=48, step=8, label="resize height", show_value=True)
    tr_width = mo.ui.slider(16, 96, value=64, step=8, label="resize width", show_value=True)
    tr_crop = mo.ui.slider(16, 96, value=40, step=8, label="crop size", show_value=True)
    tr_seed = mo.ui.number(0, 999, value=0, label="seed")
    tr_button = gui.run_button("Decode with transforms")
    mo.hstack([tr_height, tr_width, tr_crop, tr_seed, tr_button], justify="start", gap=2, wrap=True)
    return tr_button, tr_crop, tr_height, tr_seed, tr_width


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    topic,
    tr_button,
    tr_crop,
    tr_height,
    tr_seed,
    tr_width,
    viz,
):
    if not tr_button.value:
        _out = mo.md(
            "*Press the button: the first decoder transform in a process takes about a second to set up.*"
        )
    else:
        _t = gui.run(
            topic.decoder_transforms,
            height=tr_height.value,
            width=tr_width.value,
            crop=tr_crop.value,
            seed=tr_seed.value,
        )
        _out = (
            _t
            if isinstance(_t, Unavailable)
            else mo.vstack(
                [
                    mo.hstack(
                        [
                            mo.vstack(
                                [
                                    mo.md(f"`{_k}` {tuple(_v.shape[-2:])}"),
                                    gui.figure(viz.image_grid(_v[None], columns=1)),
                                ]
                            )
                            for _k, _v in _t["frames"].items()
                        ],
                        justify="start",
                    ),
                    gui.table(_t["rows"]),
                    gui.facts(
                        {
                            "full decode (ms)": _t["full decode (ms)"],
                            "torchvision": _t["torchvision"],
                        }
                    ),
                ]
            )
        )
    gui.demo(
        topic.decoder_transforms,
        _out,
        note="Frame 10 of each decode. Each image is drawn at the same width, so smaller outputs look blockier.",
    )


if __name__ == "__main__":
    app.run()
