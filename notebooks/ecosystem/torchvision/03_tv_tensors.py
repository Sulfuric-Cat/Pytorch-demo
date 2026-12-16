import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchvision/03 · TVTensors: boxes, masks, keypoints and video",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchvision import t03_tv_tensors as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(Unavailable, gui, mo, topic):
    _b = gui.run(topic.tv_tensor_basics)
    _out = (
        _b
        if isinstance(_b, Unavailable)
        else mo.vstack([gui.table(_b["types"]), gui.facts(_b["operations"])])
    )
    gui.demo(
        topic.tv_tensor_basics,
        _out,
        note="Arithmetic unwraps to a plain Tensor; clone and `.to()` keep the type (they are "
        "the documented exceptions), `.float()` does not.",
    )


@app.cell
def _(mo):
    bf_angle = mo.ui.slider(-90, 90, step=5, value=30, label="rotated box angle", show_value=True)
    bf_angle
    return (bf_angle,)


@app.cell
def _(Unavailable, bf_angle, gui, mo, topic, viz):
    _f = gui.run(topic.box_formats, angle=bf_angle.value)
    _out = (
        _f
        if isinstance(_f, Unavailable)
        else mo.vstack(
            [
                gui.table(_f["rows"]),
                gui.figure(
                    viz.eco_vision.image_panels(
                        {"orange: XYXY, blue: CXCYWHR": _f["drawing (orange XYXY, blue rotated)"]},
                        panel=3.2,
                    )
                ),
                gui.facts({_k: _f[_k] for _k in ("all formats", "rotated to XYXY")}),
            ]
        )
    )
    gui.demo(
        topic.box_formats,
        _out,
        note="The three axis-aligned formats convert exactly into each other. Positive angles "
        "turn the rotated box counter-clockwise.",
    )


@app.cell
def _(mo):
    det_crop = mo.ui.dropdown(
        ["RandomIoUCrop", "RandomZoomOut", "RandomZoomOut + RandomIoUCrop"],
        value="RandomIoUCrop",
        label="crop step",
    )
    det_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([det_crop, det_seed], justify="start", gap=2)
    return det_crop, det_seed


@app.cell
def _(Unavailable, det_crop, det_seed, gui, mo, topic, viz):
    _d = gui.run(topic.detection_pipeline, crop=det_crop.value, seed=det_seed.value)
    _out = (
        _d
        if isinstance(_d, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels(
                        {_k: _d[_k] for _k in ("before", "after")}, columns=2, panel=3.0
                    )
                ),
                gui.facts({_k: _v for _k, _v in _d.items() if _k not in ("before", "after")}),
            ]
        )
    )
    gui.demo(
        topic.detection_pipeline,
        _out,
        note="Change the seed: when the crop leaves an object's centre outside, its box, mask "
        "and label disappear together, even if part of it is still visible (try seed 2 with "
        "zoom-out + IoU crop). The keypoints (black dots, the triangle's corners) are only "
        "clamped to the border, never dropped, in this pipeline.",
    )


@app.cell
def _(mo):
    cs_shift = mo.ui.slider(0, 40, value=24, label="shift right (px)", show_value=True)
    cs_mode = mo.ui.dropdown(["soft", "hard", "None"], value="soft", label="clamping_mode")
    mo.hstack([cs_shift, cs_mode], justify="start", gap=2)
    return cs_mode, cs_shift


@app.cell
def _(cs_mode, cs_shift, gui, topic):
    gui.demo(
        topic.clamp_and_sanitize,
        gui.facts(
            gui.run(topic.clamp_and_sanitize, shift=cs_shift.value, clamping_mode=cs_mode.value)
        ),
        note="The canvas is 64 px wide. With `None` the shifted boxes stick out of the image "
        "and Sanitize drops every box that does; with `soft` or `hard` they were clamped by "
        "the shift itself and only boxes squeezed to zero width are dropped.",
    )


@app.cell
def _(mo):
    rb_angle = mo.ui.slider(-90, 90, step=5, value=35, label="rotation", show_value=True)
    rb_angle
    return (rb_angle,)


@app.cell
def _(Unavailable, gui, mo, rb_angle, topic, viz):
    _r = gui.run(topic.rotated_boxes, angle=rb_angle.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels(
                        {_k: _r[_k] for _k in ("axis-aligned (XYXY)", "rotated (CXCYWHR)")},
                        columns=2,
                        panel=3.0,
                    )
                ),
                gui.figure(
                    viz.bar_chart(
                        {
                            "before": _r["total box area before"],
                            "XYXY after": _r["total area, axis-aligned after"],
                            "CXCYWHR after": _r["total area, rotated after"],
                        },
                        ylabel="total box area (px²)",
                    )
                ),
            ]
        )
    )
    gui.demo(
        topic.rotated_boxes,
        _out,
        note="At 45° the axis-aligned boxes are largest; the rotated boxes keep their area.",
    )


@app.cell
def _(mo):
    vs_n = mo.ui.slider(2, 12, value=6, label="num_samples", show_value=True)
    vs_frames = mo.ui.slider(8, 48, step=4, value=24, label="clip length", show_value=True)
    mo.hstack([vs_n, vs_frames], justify="start", gap=2)
    return vs_frames, vs_n


@app.cell
def _(Unavailable, gui, mo, topic, viz, vs_frames, vs_n):
    _v = gui.run(topic.video_subsample, num_samples=vs_n.value, frames=vs_frames.value)
    _out = (
        _v
        if isinstance(_v, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels(
                        [
                            (f"frame {_i}", _f)
                            for _i, _f in zip(_v["frame indices picked"], _v["frames"], strict=True)
                        ]
                        + [("cropped", _f) for _f in _v["frames after one RandomResizedCrop"]],
                        columns=min(vs_n.value, 6),
                        panel=1.5,
                    )
                ),
                gui.facts(
                    {
                        _k: _x
                        for _k, _x in _v.items()
                        if _k not in ("frames", "frames after one RandomResizedCrop")
                    }
                ),
            ]
        )
    )
    gui.demo(
        topic.video_subsample,
        _out,
        note="The cropped frames all show the same window of the scene: one random draw per clip.",
    )


if __name__ == "__main__":
    app.run()
