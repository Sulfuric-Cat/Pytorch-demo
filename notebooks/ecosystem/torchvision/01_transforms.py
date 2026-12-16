import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchvision/01 · Transforms v2: geometry and color",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchvision import t01_transforms as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    geo_strength = mo.ui.slider(0.0, 1.0, step=0.05, value=0.5, label="strength", show_value=True)
    geo_seed = mo.ui.number(0, 999, value=0, label="seed")
    geo_keep = mo.ui.switch(value=True, label="draw at true pixel size")
    mo.hstack([geo_strength, geo_seed, geo_keep], justify="start", gap=2)
    return geo_keep, geo_seed, geo_strength


@app.cell
def _(Unavailable, geo_keep, geo_seed, geo_strength, gui, topic, viz):
    _g = gui.run(topic.geometry_gallery, strength=geo_strength.value, seed=geo_seed.value)
    _out = (
        _g
        if isinstance(_g, Unavailable)
        else gui.figure(
            viz.eco_vision.image_panels(
                {f"{_k}\n{_g['sizes'][_k]}": _v for _k, _v in _g["images"].items()},
                columns=4,
                panel=2.3,
                keep_size=geo_keep.value,
            )
        )
    )
    gui.demo(
        topic.geometry_gallery,
        _out,
        note="The strength slider scales the main parameter of every transform at once; the "
        "seed redraws the random ones. With *true pixel size* on, Resize and the crops show as "
        "smaller pictures and Pad as a larger one. The rotation and affine fill uncovered "
        "corners with `fill=0` (black).",
    )


@app.cell
def _(mo):
    col_strength = mo.ui.slider(0.0, 1.0, step=0.05, value=0.5, label="strength", show_value=True)
    col_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([col_strength, col_seed], justify="start", gap=2)
    return col_seed, col_strength


@app.cell
def _(Unavailable, col_seed, col_strength, gui, topic, viz):
    _c = gui.run(topic.color_gallery, strength=col_strength.value, seed=col_seed.value)
    _out = (
        _c
        if isinstance(_c, Unavailable)
        else gui.figure(viz.eco_vision.image_panels(_c["images"], columns=4, panel=2.3))
    )
    gui.demo(
        topic.color_gallery,
        _out,
        note="Raise the strength to see JPEG blocks, posterized bands and solarized "
        "(inverted above the threshold) highlights. GaussianNoise is applied to a float copy: "
        "its sigma is relative to the 0..1 range.",
    )


@app.cell
def _(mo):
    interp_scale = mo.ui.slider(0.1, 0.9, step=0.05, value=0.25, label="scale", show_value=True)
    interp_aa = mo.ui.switch(value=True, label="antialias")
    mo.hstack([interp_scale, interp_aa], justify="start", gap=2)
    return interp_aa, interp_scale


@app.cell
def _(Unavailable, gui, interp_aa, interp_scale, mo, topic, viz):
    _i = gui.run(topic.interpolation_modes, scale=interp_scale.value, antialias=interp_aa.value)
    _out = (
        _i
        if isinstance(_i, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.eco_vision.image_panels(_i["images"], columns=5, panel=2.2)),
                gui.figure(
                    viz.bar_chart(
                        _i["mean abs difference from antialiased bilinear"],
                        ylabel="mean |difference| (0..255)",
                        title="distance from a properly filtered result",
                    )
                ),
                gui.facts({"all modes in the enum": _i["all modes in the enum"]}),
            ]
        )
    )
    gui.demo(
        topic.interpolation_modes,
        _out,
        note="Switch antialias off: bilinear and bicubic then also show false rings (moire). "
        "Nearest never filters, whatever the switch says.",
    )


@app.cell
def _(Unavailable, gui, mo, topic):
    _v = gui.run(topic.conversions)
    _out = (
        _v
        if isinstance(_v, Unavailable)
        else mo.vstack(
            [gui.table(_v["rows"]), gui.facts({_k: _x for _k, _x in _v.items() if _k != "rows"})]
        )
    )
    gui.demo(
        topic.conversions,
        _out,
        note="Compare the `max` column of the two ToDtype rows: only `scale=True` maps 255 to 1.",
    )


@app.cell
def _(mo):
    white_corr = mo.ui.slider(
        0.0, 0.95, step=0.05, value=0.8, label="pixel correlation", show_value=True
    )
    white_corr
    return (white_corr,)


@app.cell
def _(Unavailable, gui, topic, viz, white_corr):
    _w = gui.run(topic.whitening, correlation=white_corr.value)
    _out = (
        _w
        if isinstance(_w, Unavailable)
        else gui.figure(
            viz.heatmap_grid(
                {_k: _w[_k] for _k in ("covariance before", "covariance after")}, columns=2
            )
        )
    )
    gui.demo(
        topic.whitening,
        _out,
        note="Before: every pair of the 16 pixels is correlated (bright off-diagonal). After ZCA "
        "whitening the covariance is the identity matrix.",
    )


@app.cell
def _(mo):
    joint_seed = mo.ui.number(0, 999, value=0, label="seed")
    joint_wrap = mo.ui.switch(value=True, label="wrap the mask in tv_tensors.Mask")
    mo.hstack([joint_seed, joint_wrap], justify="start", gap=2)
    return joint_seed, joint_wrap


@app.cell
def _(Unavailable, gui, joint_seed, joint_wrap, mo, topic, viz):
    _j = gui.run(topic.joint_image_mask, seed=joint_seed.value, wrap_mask=joint_wrap.value)
    _out = (
        _j
        if isinstance(_j, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels(
                        {
                            _k: _j[_k]
                            for _k in ("image before", "mask before", "image after", "mask after")
                        },
                        columns=4,
                        panel=2.4,
                        cmap="viridis",
                        same_scale=True,
                    )
                ),
                gui.facts(
                    {
                        _k: _j[_k]
                        for _k in (
                            "mask type",
                            "mask values after",
                            "mask pixels whose image color matches",
                        )
                    }
                ),
            ]
        )
    )
    gui.demo(
        topic.joint_image_mask,
        _out,
        note="Turn the switch off: the mask is then a plain tensor, which v2 passes through "
        "untouched because an Image is present, and the match drops to about zero.",
    )


@app.cell
def _(mo):
    fe_angle = mo.ui.slider(-180, 180, step=5, value=30, label="angle", show_value=True)
    fe_bright = mo.ui.slider(
        0.2, 3.0, step=0.1, value=1.5, label="brightness / factor", show_value=True
    )
    mo.hstack([fe_angle, fe_bright], justify="start", gap=2)
    return fe_angle, fe_bright


@app.cell
def _(Unavailable, fe_angle, fe_bright, gui, mo, topic, viz):
    _f = gui.run(topic.functional_equivalents, angle=fe_angle.value, brightness=fe_bright.value)
    _out = (
        _f
        if isinstance(_f, Unavailable)
        else mo.vstack(
            [
                gui.table(_f["rows"], page_size=25),
                gui.figure(viz.eco_vision.image_panels(_f["images"], columns=5, panel=2.0)),
                gui.facts(
                    {
                        "box before -> after horizontal_flip": _f[
                            "box before -> after horizontal_flip"
                        ]
                    }
                ),
            ]
        )
    )
    gui.demo(
        topic.functional_equivalents,
        _out,
        note="Every row is bit-identical. The images show functionals whose parameters you pass "
        "yourself. The flipped box moves to the other side of the 64-pixel canvas.",
    )


if __name__ == "__main__":
    app.run()
