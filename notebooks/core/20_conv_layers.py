import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/20 · Convolution, pooling and vision layers",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t20_conv_layers as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    kernel_border = mo.ui.dropdown(
        ["replicate", "reflect", "zeros", "circular"], value="replicate", label="border handling"
    )
    kernel_border
    return (kernel_border,)


@app.cell
def _(Unavailable, gui, kernel_border, mo, topic, viz):
    _k = gui.run(topic.hand_made_kernels, padding_mode=kernel_border.value)
    _out = (
        _k
        if isinstance(_k, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.nn.matrix_grid(_k["kernels"], columns=4, diverging=True, cell=0.5)),
                gui.figure(
                    viz.nn.image_panels(
                        {"input": _k["image"]} | _k["filtered"], columns=3, panel=2.0
                    )
                ),
                gui.facts(
                    {
                        _n: _k[_n]
                        for _n in (
                            "output shape",
                            "nn.Conv2d with the same weights gives the same result",
                        )
                    }
                ),
            ]
        )
    )
    gui.demo(
        topic.hand_made_kernels,
        _out,
        note="Top: the 3x3 weights (red positive, blue negative). Below: the image after each one. Switch the border handling to `zeros` and the edge filters draw a frame around the image that is not in the data.",
    )


@app.cell
def _(mo):
    cs_size = mo.ui.slider(4, 24, value=12, label="input size", show_value=True)
    cs_kernel = mo.ui.slider(1, 7, value=3, label="kernel", show_value=True)
    cs_stride = mo.ui.slider(1, 4, value=1, label="stride", show_value=True)
    cs_padding = mo.ui.slider(0, 4, value=0, label="padding", show_value=True)
    cs_dilation = mo.ui.slider(1, 3, value=1, label="dilation", show_value=True)
    cs_groups = mo.ui.dropdown(
        {"1": 1, "2": 2, "4 (depthwise)": 4}, value="1", label="groups (4 channels)"
    )
    cs_transposed = mo.ui.switch(value=False, label="transposed")
    mo.vstack(
        [
            mo.hstack([cs_size, cs_kernel, cs_stride], justify="start", gap=2),
            mo.hstack([cs_padding, cs_dilation, cs_groups, cs_transposed], justify="start", gap=2),
        ]
    )
    return (
        cs_dilation,
        cs_groups,
        cs_kernel,
        cs_padding,
        cs_size,
        cs_stride,
        cs_transposed,
    )


@app.cell
def _(
    Unavailable,
    cs_dilation,
    cs_groups,
    cs_kernel,
    cs_padding,
    cs_size,
    cs_stride,
    cs_transposed,
    gui,
    mo,
    topic,
    viz,
):
    _c = gui.run(
        topic.conv_output_size,
        size=cs_size.value,
        kernel=cs_kernel.value,
        stride=cs_stride.value,
        padding=cs_padding.value,
        dilation=cs_dilation.value,
        groups=cs_groups.value,
        transposed=cs_transposed.value,
    )
    if isinstance(_c, Unavailable):
        _out = _c
    elif "error" in _c:
        _out = mo.callout(
            mo.md(f"**No valid layer for these settings:** {_c['error']}"), kind="warn"
        )
    else:
        _out = mo.vstack(
            [
                gui.facts({_n: _v for _n, _v in _c.items() if _n != "coverage"}),
                gui.figure(
                    viz.nn.matrix_grid(
                        {
                            "which input positions (columns) feed each output position (rows)": _c[
                                "coverage"
                            ]
                        },
                        annotate=False,
                        cmap="Blues",
                        cell=0.3,
                        max_panel=6.0,
                        xlabel="input position",
                        ylabel="output position",
                    )
                ),
            ]
        )
    gui.demo(
        topic.conv_output_size,
        _out,
        note="Raise the stride to see rows spread apart and, when it does not divide evenly, a last input column that nothing reads. Dilation spreads the taps of one row apart. Padding adds taps that fall outside the picture (they are not drawn).",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.conv_family, gui.table(gui.run(topic.conv_family)))


@app.cell
def _(mo):
    uf_kernel = mo.ui.slider(1, 4, value=3, label="kernel", show_value=True)
    uf_stride = mo.ui.slider(1, 3, value=1, label="stride", show_value=True)
    mo.hstack([uf_kernel, uf_stride], justify="start", gap=2)
    return uf_kernel, uf_stride


@app.cell
def _(Unavailable, gui, mo, topic, uf_kernel, uf_stride, viz):
    _u = gui.run(topic.unfold_fold, kernel=uf_kernel.value, stride=uf_stride.value)
    _out = (
        _u
        if isinstance(_u, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.matrix_grid(
                        {
                            "input": _u["input"],
                            "first patch": _u["first patch"],
                            "overlap count after fold": _u["overlap count"],
                        },
                        columns=3,
                    )
                ),
                gui.facts(
                    {
                        _n: _v
                        for _n, _v in _u.items()
                        if _n not in ("input", "first patch", "overlap count")
                    }
                ),
            ]
        )
    )
    gui.demo(
        topic.unfold_fold,
        _out,
        note="With kernel = stride the patches tile the image, every pixel is covered once and Fold inverts Unfold exactly.",
    )


@app.cell
def _(mo):
    pad = mo.ui.slider(0, 4, value=2, label="padding", show_value=True)
    pad_value = mo.ui.slider(
        -5.0, 9.0, step=1.0, value=9.0, label="constant value", show_value=True
    )
    mo.hstack([pad, pad_value], justify="start", gap=2)
    return pad, pad_value


@app.cell
def _(Unavailable, gui, mo, pad, pad_value, topic, viz):
    _p = gui.run(topic.padding_gallery, pad=pad.value, value=pad_value.value)
    _out = (
        _p
        if isinstance(_p, Unavailable)
        else mo.vstack(
            [
                mo.md("**1-D: the input is `[1, 2, 3, 4, 5]`**"),
                gui.figure(viz.nn.matrix_grid(_p["1d"], columns=1, cell=0.5, max_panel=5.5)),
                mo.md(
                    "**2-D: the input is the 3x3 grid `1..9`** (padding is capped at 2 here, the most reflection allows on 3 pixels)"
                ),
                gui.figure(viz.nn.matrix_grid(_p["2d"], columns=3, cell=0.42)),
                gui.table(_p["shapes"]),
                gui.figure(
                    viz.nn.matrix_grid(
                        {"F.pad(x, (2, 0, 0, 1))": _p["F.pad(x, (2, 0, 0, 1)): left 2, bottom 1"]},
                        cell=0.5,
                    )
                ),
                gui.facts(
                    {
                        _n: _p[_n]
                        for _n in (
                            "F.pad(x, (-1, -1, 0, 0)) crops to",
                            "F.pad mode equals the layer",
                            "Conv1d padding_mode: value seen left of each position",
                        )
                    }
                ),
            ]
        )
    )
    gui.demo(topic.padding_gallery, _out)


@app.cell
def _(mo):
    pool_kernel = mo.ui.slider(2, 4, value=2, label="kernel", show_value=True)
    pool_stride = mo.ui.slider(1, 3, value=2, label="stride", show_value=True)
    pool_p = mo.ui.dropdown(
        {"1 (sum)": 1.0, "2": 2.0, "8 (close to max)": 8.0}, value="2", label="LPPool norm_type"
    )
    pool_seed = mo.ui.number(0, 99, value=0, label="seed")
    mo.hstack([pool_kernel, pool_stride, pool_p, pool_seed], justify="start", gap=2)
    return pool_kernel, pool_p, pool_seed, pool_stride


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    pool_kernel,
    pool_p,
    pool_seed,
    pool_stride,
    topic,
    viz,
):
    _g = gui.run(
        topic.pooling_gallery,
        kernel=pool_kernel.value,
        stride=pool_stride.value,
        norm_type=pool_p.value,
        seed=pool_seed.value,
    )
    _out = (
        _g
        if isinstance(_g, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.nn.matrix_grid(_g["2d"], columns=4, cell=0.45)),
                gui.facts(_g["options"]),
                mo.accordion(
                    {
                        "1-D, 2-D and 3-D classes with their functional forms": gui.table(
                            _g["family"]
                        )
                    }
                ),
            ]
        )
    )
    gui.demo(topic.pooling_gallery, _out, note="All panels pool the same 6x6 input (first panel).")


@app.cell
def _(mo):
    unpool_seed = mo.ui.number(0, 99, value=0, label="seed")
    unpool_seed
    return (unpool_seed,)


@app.cell
def _(Unavailable, gui, mo, topic, unpool_seed, viz):
    _m = gui.run(topic.max_unpool, seed=unpool_seed.value)
    _shown = ("input", "pooled", "indices (flat positions)", "unpooled")
    _out = (
        _m
        if isinstance(_m, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.nn.matrix_grid({_n: _m[_n] for _n in _shown}, columns=4, cell=0.5)),
                gui.facts(
                    {_n: _v for _n, _v in _m.items() if _n not in _shown and _n != "family"}
                    | _m["family"]
                ),
            ]
        )
    )
    gui.demo(topic.max_unpool, _out)


@app.cell
def _(mo):
    tc_kernel = mo.ui.slider(2, 5, value=3, label="kernel", show_value=True)
    tc_stride = mo.ui.slider(1, 3, value=2, label="stride", show_value=True)
    mo.hstack([tc_kernel, tc_stride], justify="start", gap=2)
    return tc_kernel, tc_stride


@app.cell
def _(Unavailable, gui, mo, tc_kernel, tc_stride, topic, viz):
    _t = gui.run(topic.transposed_checkerboard, kernel=tc_kernel.value, stride=tc_stride.value)
    _maps = ("ConvTranspose2d: contributions per output pixel", "upsample + Conv2d")
    _out = (
        _t
        if isinstance(_t, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.matrix_grid(
                        {_n: _t[_n] for _n in _maps},
                        columns=2,
                        annotate=True,
                        cell=0.3,
                        max_panel=4.6,
                    )
                ),
                gui.facts({_n: _v for _n, _v in _t.items() if _n not in _maps}),
            ]
        )
    )
    gui.demo(
        topic.transposed_checkerboard,
        _out,
        note="Input and weights are all ones, so each number is how many kernel stamps landed on that pixel. Kernel 3 with stride 2 gives the checkerboard; kernel 4 with stride 2 (or 2 with 2) is even.",
    )


@app.cell
def _(mo):
    factor = mo.ui.slider(1, 3, value=2, label="upscale factor", show_value=True)
    factor
    return (factor,)


@app.cell
def _(Unavailable, factor, gui, mo, topic, viz):
    _v = gui.run(topic.vision_layers, factor=factor.value)
    _maps = (
        "PixelShuffle output (channel ids as values)",
        "2x2 input",
        "UpsamplingNearest2d",
        "UpsamplingBilinear2d",
    )
    _out = (
        _v
        if isinstance(_v, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.nn.matrix_grid({_n: _v[_n] for _n in _maps}, columns=4, cell=0.5)),
                gui.facts({_n: _x for _n, _x in _v.items() if _n not in _maps}),
            ]
        )
    )
    gui.demo(
        topic.vision_layers,
        _out,
        note="In the first panel each number is the input channel the pixel came from: PixelShuffle lays r·r channels out as an r×r block.",
    )


@app.cell
def _(mo):
    ip_scale = mo.ui.dropdown(
        {"x0.25": 0.25, "x0.5": 0.5, "x2": 2.0, "x3": 3.0}, value="x3", label="scale"
    )
    ip_align = mo.ui.switch(value=False, label="align_corners")
    ip_antialias = mo.ui.switch(value=False, label="antialias")
    mo.hstack([ip_scale, ip_align, ip_antialias], justify="start", gap=2)
    return ip_align, ip_antialias, ip_scale


@app.cell
def _(Unavailable, gui, ip_align, ip_antialias, ip_scale, mo, topic, viz):
    _i = gui.run(
        topic.interpolate_modes,
        scale=ip_scale.value,
        align_corners=ip_align.value,
        antialias=ip_antialias.value,
    )
    _out = (
        _i
        if isinstance(_i, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.image_panels(_i["images"], columns=3, panel=2.0, value_range=(0.0, 1.0))
                ),
                gui.facts(_i["facts"]),
            ]
        )
    )
    gui.demo(
        topic.interpolate_modes,
        _out,
        note="The right half of the input is thin stripes: one bright column in three, so its true average is 1/3 (dark gray). Scale down by 0.25 without `antialias`: bilinear and bicubic read only a couple of source pixels per output pixel and invent a coarse new pattern (aliasing). Turn `antialias` on and the stripes blend into the correct even gray. All panels share one gray scale (0 to 1), so bicubic overshoot is clipped in the picture; the facts list its real range.",
    )


@app.cell
def _(mo):
    st_angle = mo.ui.slider(-180, 180, step=5, value=30, label="angle (degrees)", show_value=True)
    st_zoom = mo.ui.slider(0.5, 3.0, step=0.25, value=1.0, label="zoom", show_value=True)
    st_x = mo.ui.slider(-1.0, 1.0, step=0.1, value=0.0, label="shift x", show_value=True)
    st_y = mo.ui.slider(-1.0, 1.0, step=0.1, value=0.0, label="shift y", show_value=True)
    st_mode = mo.ui.dropdown(["bilinear", "nearest", "bicubic"], value="bilinear", label="mode")
    st_pad = mo.ui.dropdown(["zeros", "border", "reflection"], value="zeros", label="padding_mode")
    mo.vstack(
        [
            mo.hstack([st_angle, st_zoom, st_x, st_y], justify="start", gap=2),
            mo.hstack([st_mode, st_pad], justify="start", gap=2),
        ]
    )
    return st_angle, st_mode, st_pad, st_x, st_y, st_zoom


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    st_angle,
    st_mode,
    st_pad,
    st_x,
    st_y,
    st_zoom,
    topic,
    viz,
):
    _s = gui.run(
        topic.spatial_transform,
        angle=float(st_angle.value),
        zoom=st_zoom.value,
        shift_x=st_x.value,
        shift_y=st_y.value,
        mode=st_mode.value,
        padding_mode=st_pad.value,
    )
    _out = (
        _s
        if isinstance(_s, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.image_panels(
                        {
                            "input": _s["input"],
                            "grid_sample(input, affine_grid(theta))": _s["warped"],
                        },
                        columns=2,
                        panel=2.8,
                        value_range=(0.0, 1.0),
                    )
                ),
                gui.facts({_n: _v for _n, _v in _s.items() if _n not in ("input", "warped")}),
            ]
        )
    )
    gui.demo(
        topic.spatial_transform,
        _out,
        note="Shifts are in normalized units: the image spans -1 to 1. A positive `shift x` moves the *sampling* window right, so the content moves left: theta maps output coordinates to input coordinates.",
    )


@app.cell
def _(mo):
    rf_layers = mo.ui.slider(1, 8, value=4, label="layers", show_value=True)
    rf_kernel = mo.ui.slider(2, 7, value=3, label="kernel", show_value=True)
    rf_stride = mo.ui.slider(1, 3, value=1, label="stride", show_value=True)
    rf_dilation = mo.ui.slider(1, 3, value=1, label="dilation", show_value=True)
    mo.hstack([rf_layers, rf_kernel, rf_stride, rf_dilation], justify="start", gap=2)
    return rf_dilation, rf_kernel, rf_layers, rf_stride


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    rf_dilation,
    rf_kernel,
    rf_layers,
    rf_stride,
    topic,
    viz,
):
    _r = gui.run(
        topic.receptive_field,
        layers=rf_layers.value,
        kernel=rf_kernel.value,
        stride=rf_stride.value,
        dilation=rf_dilation.value,
    )
    if isinstance(_r, Unavailable):
        _out = _r
    elif "error" in _r:
        _out = mo.vstack(
            [
                mo.callout(mo.md(f"**Cannot measure:** {_r['error']}"), kind="warn"),
                gui.facts({_n: _v for _n, _v in _r.items() if _n != "error"}),
            ]
        )
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.nn.matrix_grid(
                        {
                            "influence of each input pixel on the centre output (65x65 input)": _r[
                                "influence"
                            ]
                        },
                        annotate=False,
                        cmap="magma",
                        cell=0.07,
                        max_panel=4.4,
                        colorbar=True,
                    )
                ),
                gui.facts({_n: _v for _n, _v in _r.items() if _n != "influence"}),
            ]
        )
    gui.demo(
        topic.receptive_field,
        _out,
        note="The bright blob is the receptive field of one output unit. Stride multiplies the growth of every later layer; dilation widens the field without more weights (and leaves holes when used alone).",
    )


if __name__ == "__main__":
    app.run()
