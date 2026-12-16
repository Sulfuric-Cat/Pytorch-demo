import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="torchcodec/01 · Video decoding")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchcodec import t01_video_decoding as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    meta_frames = mo.ui.slider(12, 240, value=48, step=12, label="frames", show_value=True)
    meta_fps = mo.ui.dropdown({"12": 12, "24": 24, "30": 30, "60": 60}, value="24", label="fps")
    mo.hstack([meta_frames, meta_fps], justify="start", gap=2)
    return meta_fps, meta_frames


@app.cell
def _(Unavailable, gui, meta_fps, meta_frames, mo, topic, viz):
    _m = gui.run(topic.metadata, frames=meta_frames.value, fps=meta_fps.value)
    gui.demo(
        topic.metadata,
        _m
        if isinstance(_m, Unavailable)
        else mo.vstack(
            [
                mo.md("**The source frames** (before encoding)"),
                gui.figure(viz.image_grid(_m["frames"], columns=8)),
                mo.md(f"Encoded size: **{_m['encoded bytes']} bytes**"),
                mo.hstack(
                    [gui.facts(_m["summary"]), gui.facts(_m["container"])],
                    widths=[1, 1],
                    align="start",
                ),
                mo.accordion({"Every VideoStreamMetadata field": gui.table(_m["stream"])}),
            ]
        ),
        note="The `_from_header` values are what the file claims; `_from_content` values come from scanning its packets.",
    )


@app.cell
def _(mo):
    idx_index = mo.ui.slider(-48, 47, value=5, label="index", show_value=True)
    idx_start = mo.ui.slider(0, 47, value=0, label="start", show_value=True)
    idx_stop = mo.ui.slider(1, 48, value=48, label="stop", show_value=True)
    idx_step = mo.ui.slider(1, 12, value=6, label="step", show_value=True)
    mo.hstack([idx_index, idx_start, idx_stop, idx_step], justify="start", gap=2)
    return idx_index, idx_start, idx_step, idx_stop


@app.cell
def _(
    Unavailable,
    gui,
    idx_index,
    idx_start,
    idx_step,
    idx_stop,
    mo,
    topic,
    viz,
):
    _r = gui.run(
        topic.indexing,
        index=idx_index.value,
        start=idx_start.value,
        stop=idx_stop.value,
        step=idx_step.value,
    )
    gui.demo(
        topic.indexing,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                mo.md("*The slice is empty.*")
                if len(_r["frames"]) == 0
                else gui.figure(viz.image_grid(_r["frames"], columns=8, titles=_r["titles"])),
                gui.facts(_r["facts"]),
            ]
        ),
    )


@app.cell
def _(mo):
    acc_index = mo.ui.slider(0, 47, value=10, label="index", show_value=True)
    acc_seconds = mo.ui.slider(0.0, 1.99, value=1.0, step=0.01, label="seconds", show_value=True)
    acc_start = mo.ui.slider(
        0.0, 1.9, value=0.5, step=0.05, label="range start (s)", show_value=True
    )
    acc_stop = mo.ui.slider(0.1, 2.0, value=1.0, step=0.05, label="range stop (s)", show_value=True)
    acc_fps = mo.ui.slider(1.0, 48.0, value=6.0, step=1.0, label="resample fps", show_value=True)
    mo.hstack(
        [acc_index, acc_seconds, acc_start, acc_stop, acc_fps], justify="start", gap=2, wrap=True
    )
    return acc_fps, acc_index, acc_seconds, acc_start, acc_stop


@app.cell
def _(
    Unavailable,
    acc_fps,
    acc_index,
    acc_seconds,
    acc_start,
    acc_stop,
    gui,
    mo,
    topic,
    viz,
):
    _a = gui.run(
        topic.access_methods,
        index=acc_index.value,
        seconds=acc_seconds.value,
        start=acc_start.value,
        stop=max(acc_stop.value, acc_start.value + 0.05),
        fps=acc_fps.value,
    )
    gui.demo(
        topic.access_methods,
        _a
        if isinstance(_a, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.eco_media.frame_timeline(_a["timeline"], _a["duration"])),
                gui.table(_a["rows"]),
                gui.facts(_a["facts"]),
            ]
        ),
        note="Each bar is one returned frame, drawn from its pts for its duration. The clip has 48 frames at 24 fps.",
    )


@app.cell
def _(mo):
    seek_frames = mo.ui.slider(48, 960, value=240, step=48, label="frames", show_value=True)
    seek_gop = mo.ui.slider(1, 96, value=24, label="keyframe every", show_value=True)
    mo.hstack([seek_frames, seek_gop], justify="start", gap=2)
    return seek_frames, seek_gop


@app.cell
def _(Unavailable, gui, mo, seek_frames, seek_gop, topic):
    _s = gui.run(topic.seek_modes, frames=seek_frames.value, keyframe_every=seek_gop.value)
    gui.demo(
        topic.seek_modes,
        _s
        if isinstance(_s, Unavailable)
        else mo.vstack(
            [
                gui.table(_s["rows"]),
                gui.facts(
                    {
                        "same frames in all modes": _s["same frames in all modes"],
                        "keyframe indices": _s["keyframes"],
                    }
                ),
            ]
        ),
        note="Timings are tiny for a 64 x 64 clip; the scan of exact mode grows with the file length.",
    )


@app.cell
def _(Unavailable, gui, mo, topic):
    _o = gui.run(topic.options)
    gui.demo(
        topic.options,
        _o
        if isinstance(_o, Unavailable)
        else mo.vstack(
            [
                gui.table(_o["rows"]),
                mo.hstack(
                    [
                        gui.facts(_o["decode all frames (ms)"]),
                        gui.facts(_o["same frame from every source"]),
                        gui.facts(_o["cpu_fallback"]),
                    ],
                    align="start",
                ),
            ]
        ),
    )


if __name__ == "__main__":
    app.run()
