import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchvision/08 · Drawing and grid utilities",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchvision import t08_utils as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    g_nrow = mo.ui.slider(1, 8, value=4, label="nrow", show_value=True)
    g_pad = mo.ui.slider(0, 10, value=2, label="padding", show_value=True)
    g_norm = mo.ui.switch(value=False, label="normalize")
    g_each = mo.ui.switch(value=False, label="scale_each")
    g_padv = mo.ui.slider(0.0, 1.0, step=0.1, value=1.0, label="pad_value", show_value=True)
    mo.hstack([g_nrow, g_pad, g_padv, g_norm, g_each], justify="start", gap=2)
    return g_each, g_norm, g_nrow, g_pad, g_padv


@app.cell
def _(Unavailable, g_each, g_norm, g_nrow, g_pad, g_padv, gui, mo, topic, viz):
    _g = gui.run(
        topic.grid,
        nrow=g_nrow.value,
        padding=g_pad.value,
        normalize=g_norm.value,
        scale_each=g_each.value,
        pad_value=g_padv.value,
    )
    _out = (
        _g
        if isinstance(_g, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels({"make_grid output": _g["grid"]}, panel=6.0)
                ),
                gui.facts({_k: _v for _k, _v in _g.items() if _k != "grid"}),
            ]
        )
    )
    gui.demo(
        topic.grid,
        _out,
        note="Image i of the batch is scaled to (i + 1) / 8 of full brightness. normalize "
        "stretches the whole batch; add scale_each and every image is stretched on its own.",
    )


@app.cell
def _(mo):
    db_width = mo.ui.slider(1, 6, value=2, label="width", show_value=True)
    db_font = mo.ui.slider(6, 24, value=12, label="font_size", show_value=True)
    db_fill = mo.ui.switch(value=False, label="fill")
    db_fill_labels = mo.ui.switch(value=True, label="fill_labels")
    mo.hstack([db_width, db_font, db_fill, db_fill_labels], justify="start", gap=2)
    return db_fill, db_fill_labels, db_font, db_width


@app.cell
def _(
    Unavailable,
    db_fill,
    db_fill_labels,
    db_font,
    db_width,
    gui,
    mo,
    topic,
    viz,
):
    _b = gui.run(
        topic.draw_boxes,
        width=db_width.value,
        fill=db_fill.value,
        font_size=db_font.value,
        fill_labels=db_fill_labels.value,
    )
    _out = (
        _b
        if isinstance(_b, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels({"draw_bounding_boxes": _b["drawn"]}, panel=3.6)
                ),
                gui.facts({_k: _v for _k, _v in _b.items() if _k != "drawn"}),
            ]
        )
    )
    gui.demo(topic.draw_boxes, _out)


@app.cell
def _(mo):
    dm_alpha = mo.ui.slider(0.0, 1.0, step=0.05, value=0.6, label="alpha", show_value=True)
    dm_map = mo.ui.switch(value=False, label="from a label map")
    mo.hstack([dm_alpha, dm_map], justify="start", gap=2)
    return dm_alpha, dm_map


@app.cell
def _(Unavailable, dm_alpha, dm_map, gui, mo, topic, viz):
    _m = gui.run(topic.draw_masks, alpha=dm_alpha.value, from_label_map=dm_map.value)
    _out = (
        _m
        if isinstance(_m, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels({"draw_segmentation_masks": _m["drawn"]}, panel=3.6)
                ),
                gui.facts({_k: _v for _k, _v in _m.items() if _k != "drawn"}),
            ]
        )
    )
    gui.demo(topic.draw_masks, _out, note="alpha 0 shows the image, alpha 1 only the mask colors.")


@app.cell
def _(mo):
    sk_radius = mo.ui.slider(1, 10, value=4, label="radius", show_value=True)
    sk_width = mo.ui.slider(1, 8, value=3, label="width", show_value=True)
    sk_hide = mo.ui.switch(value=False, label="mark the right hand not visible")
    mo.hstack([sk_radius, sk_width, sk_hide], justify="start", gap=2)
    return sk_hide, sk_radius, sk_width


@app.cell
def _(Unavailable, gui, mo, sk_hide, sk_radius, sk_width, topic, viz):
    _k = gui.run(
        topic.draw_skeleton,
        radius=sk_radius.value,
        width=sk_width.value,
        hide_right_hand=sk_hide.value,
    )
    _out = (
        _k
        if isinstance(_k, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.eco_vision.image_panels({"draw_keypoints": _k["drawn"]}, panel=3.2)),
                gui.facts({_n: _v for _n, _v in _k.items() if _n != "drawn"}),
            ]
        )
    )
    gui.demo(topic.draw_skeleton, _out)


@app.cell
def _(mo):
    fc_scale = mo.ui.slider(0.1, 10.0, step=0.1, value=1.0, label="flow scale", show_value=True)
    fc_scale
    return (fc_scale,)


@app.cell
def _(Unavailable, fc_scale, gui, mo, topic, viz):
    _f = gui.run(topic.flow_colors, scale=fc_scale.value)
    _out = (
        _f
        if isinstance(_f, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.eco_vision.image_panels(_f["images"], columns=5, panel=2.0)),
                gui.facts({_k: _v for _k, _v in _f.items() if _k != "images"}),
            ]
        )
    )
    gui.demo(
        topic.flow_colors,
        _out,
        note="The scale slider changes nothing: flow_to_image normalises by the largest "
        "vector. White is zero motion (the centre of rotation and zoom).",
    )


@app.cell
def _(mo):
    sv_nrow = mo.ui.slider(1, 8, value=4, label="nrow", show_value=True)
    sv_fmt = mo.ui.dropdown(["png", "jpg"], value="png", label="format")
    mo.hstack([sv_nrow, sv_fmt], justify="start", gap=2)
    return sv_fmt, sv_nrow


@app.cell
def _(Unavailable, gui, mo, sv_fmt, sv_nrow, topic, viz):
    _s = gui.run(topic.save_roundtrip, nrow=sv_nrow.value, fmt=sv_fmt.value)
    _out = (
        _s
        if isinstance(_s, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels({"read back from disk": _s["read back"]}, panel=5.0)
                ),
                gui.facts({_k: _v for _k, _v in _s.items() if _k != "read back"}),
            ]
        )
    )
    gui.demo(topic.save_roundtrip, _out)


if __name__ == "__main__":
    app.run()
