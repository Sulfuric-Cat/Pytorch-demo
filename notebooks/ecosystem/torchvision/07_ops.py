import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchvision/07 · Operators: NMS, RoI, boxes, losses and layers",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchvision import t07_ops as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    nms_iou = mo.ui.slider(0.05, 0.95, step=0.05, value=0.5, label="iou_threshold", show_value=True)
    nms_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([nms_iou, nms_seed], justify="start", gap=2)
    return nms_iou, nms_seed


@app.cell
def _(Unavailable, gui, mo, nms_iou, nms_seed, topic, viz):
    _n = gui.run(topic.nms_demo, iou_threshold=nms_iou.value, seed=nms_seed.value)
    _gray = {"edgecolor": "#999999", "linestyle": "--", "linewidth": 0.9}
    _out = (
        _n
        if isinstance(_n, Unavailable)
        else mo.vstack(
            [
                mo.hstack(
                    [
                        gui.figure(
                            viz.eco_vision.box_layout(
                                {"candidates": _n["boxes"]},
                                (128, 128),
                                scores=_n["scores"],
                                title="all candidates with scores",
                            )
                        ),
                        gui.figure(
                            viz.eco_vision.box_layout(
                                {"suppressed": _n["suppressed by nms"], "kept": _n["kept by nms"]},
                                (128, 128),
                                styles={"suppressed": _gray},
                                title="nms",
                            )
                        ),
                        gui.figure(
                            viz.eco_vision.box_layout(
                                {"kept": _n["kept by batched_nms"]},
                                (128, 128),
                                title="batched_nms (per class)",
                            )
                        ),
                    ],
                    wrap=True,
                ),
                gui.facts(
                    {
                        _k: _n[_k]
                        for _k in (
                            "candidates",
                            "kept (nms)",
                            "kept (batched_nms)",
                            "kept indices are sorted by score",
                        )
                    }
                ),
            ]
        )
    )
    gui.demo(
        topic.nms_demo,
        _out,
        note="The top-left cluster contains two classes at the same place: nms keeps one box "
        "there, batched_nms one per class. A lower threshold suppresses more.",
    )


@app.cell
def _(mo):
    iou_ratio = mo.ui.slider(
        0.25, 2.0, step=0.25, value=1.0, label="height of B / height of A", show_value=True
    )
    iou_ratio
    return (iou_ratio,)


@app.cell
def _(Unavailable, gui, iou_ratio, mo, topic, viz):
    _i = gui.run(topic.iou_variants, height_ratio=iou_ratio.value)
    _out = (
        _i
        if isinstance(_i, Unavailable)
        else mo.vstack(
            [
                mo.hstack(
                    [
                        gui.figure(
                            viz.line_chart(
                                _i["scores"],
                                x=_i["offsets"].tolist(),
                                xlabel="horizontal offset of B (px)",
                                ylabel="score",
                            )
                        ),
                        gui.figure(
                            viz.line_chart(
                                _i["losses"],
                                x=_i["offsets"].tolist(),
                                xlabel="horizontal offset of B (px)",
                                ylabel="loss",
                            )
                        ),
                    ],
                    wrap=True,
                ),
                gui.facts({"loss equals 1 - score": _i["loss equals 1 - score"]}),
            ]
        )
    )
    gui.demo(
        topic.iou_variants,
        _out,
        note="Box A is 40x40; B has the same width. Beyond an offset of ±40 the IoU is flat at "
        "zero while the other three keep sloping. Change B's height: CIoU drops below DIoU "
        "because of its aspect-ratio term.",
    )


@app.cell
def _(mo):
    bu_min = mo.ui.slider(0, 60, value=20, label="remove_small_boxes min_size", show_value=True)
    bu_min
    return (bu_min,)


@app.cell
def _(bu_min, gui, topic):
    gui.demo(topic.box_utilities, gui.facts(gui.run(topic.box_utilities, min_size=bu_min.value)))


@app.cell
def _(mo):
    fl_gamma = mo.ui.slider(0.0, 5.0, step=0.5, value=2.0, label="gamma", show_value=True)
    fl_alpha = mo.ui.slider(0.05, 0.95, step=0.05, value=0.25, label="alpha", show_value=True)
    mo.hstack([fl_gamma, fl_alpha], justify="start", gap=2)
    return fl_alpha, fl_gamma


@app.cell
def _(Unavailable, fl_alpha, fl_gamma, gui, mo, topic, viz):
    _f = gui.run(topic.focal_loss, gamma=fl_gamma.value, alpha=fl_alpha.value)
    _out = (
        _f
        if isinstance(_f, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.line_chart(
                        _f["curves"],
                        x=_f["p (probability of the true class)"].tolist(),
                        xlabel="probability of the true class",
                        ylabel="loss",
                        logy=True,
                    )
                ),
                gui.facts(
                    {
                        _k: _f[_k]
                        for _k in (
                            "loss ratio focal/CE at p=0.9",
                            "focal with gamma=0 equals alpha * CE",
                        )
                    }
                ),
            ]
        )
    )
    gui.demo(
        topic.focal_loss,
        _out,
        note="Log scale: at p = 0.9 the focal loss is orders of magnitude below cross-entropy.",
    )


@app.cell
def _(mo):
    roi_size = mo.ui.slider(2, 14, value=7, label="output_size", show_value=True)
    roi_ratio = mo.ui.slider(
        -1, 4, value=2, label="sampling_ratio (-1 = adaptive)", show_value=True
    )
    roi_aligned = mo.ui.switch(value=True, label="aligned")
    mo.hstack([roi_size, roi_ratio, roi_aligned], justify="start", gap=2)
    return roi_aligned, roi_ratio, roi_size


@app.cell
def _(Unavailable, gui, mo, roi_aligned, roi_ratio, roi_size, topic, viz):
    _r = gui.run(
        topic.roi_pooling,
        output_size=roi_size.value,
        sampling_ratio=roi_ratio.value,
        aligned=roi_aligned.value,
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels(
                        [
                            (f"{_kind} · box {_b}", _r[_kind][_b])
                            for _kind in ("roi_align", "roi_pool", "roi_align on the stride-4 map")
                            for _b in range(3)
                        ],
                        columns=3,
                        panel=1.8,
                        title_size=7,
                    )
                ),
                gui.facts({_k: _v for _k, _v in _r.items() if not _k.startswith("roi_")}),
            ]
        )
    )
    gui.demo(
        topic.roi_pooling,
        _out,
        note="Each row is one method, each column one of the scene's three boxes, resampled to output_size x output_size.",
    )


@app.cell
def _(mo):
    ps_size = mo.ui.slider(2, 5, value=3, label="output_size", show_value=True)
    ps_size
    return (ps_size,)


@app.cell
def _(Unavailable, gui, mo, ps_size, topic, viz):
    _p = gui.run(topic.position_sensitive, output_size=ps_size.value)
    _out = (
        _p
        if isinstance(_p, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.heatmap_grid(
                        {_k: _p[_k] for _k in ("ps_roi_align bins", "ps_roi_pool bins")}, columns=2
                    )
                ),
                gui.facts({_k: _v for _k, _v in _p.items() if not _k.endswith("bins")}),
            ]
        )
    )
    gui.demo(topic.position_sensitive, _out, note="Each bin shows the channel it was read from.")


@app.cell
def _(Unavailable, gui, mo, topic, viz):
    _y = gui.run(topic.pyramid)
    _out = (
        _y
        if isinstance(_y, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.level_assignment(
                        _y["boxes"],
                        _y["level chosen"],
                        (128, 128),
                        title="pyramid level used for each box",
                    )
                ),
                gui.facts({_k: _v for _k, _v in _y.items() if _k != "boxes"}),
            ]
        )
    )
    gui.demo(
        topic.pyramid,
        _out,
        note="The FPN keeps each map's resolution, gives all of them 24 channels and adds a "
        "`pool` level (LastLevelMaxPool). canonical_scale is 56 here, instead of 224, so that "
        "boxes in a 128-pixel image spread over the levels.",
    )


@app.cell
def _(Unavailable, gui, mo, topic):
    _l = gui.run(topic.layers)
    _out = (
        _l
        if isinstance(_l, Unavailable)
        else mo.vstack(
            [gui.table(_l["rows"]), gui.facts({_k: _v for _k, _v in _l.items() if _k != "rows"})]
        )
    )
    gui.demo(topic.layers, _out)


@app.cell
def _(mo):
    rg_p = mo.ui.slider(0.05, 0.6, step=0.05, value=0.2, label="p", show_value=True)
    rg_block = mo.ui.slider(1, 9, step=2, value=5, label="block_size", show_value=True)
    rg_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([rg_p, rg_block, rg_seed], justify="start", gap=2)
    return rg_block, rg_p, rg_seed


@app.cell
def _(Unavailable, gui, mo, rg_block, rg_p, rg_seed, topic, viz):
    _g = gui.run(topic.regularisers, p=rg_p.value, block_size=rg_block.value, seed=rg_seed.value)
    _out = (
        _g
        if isinstance(_g, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels(
                        {
                            _k: _g[_k]
                            for _k in ("dropout", "drop_block2d", "drop_block3d (first frame)")
                        },
                        columns=3,
                        panel=2.4,
                        cmap="gray",
                        same_scale=True,
                    )
                ),
                gui.facts({_k: _v for _k, _v in _g.items() if not hasattr(_v, "shape")}),
            ]
        )
    )
    gui.demo(
        topic.regularisers,
        _out,
        note="Black is dropped. Both dropout and DropBlock remove about the share p, in very different patterns.",
    )


if __name__ == "__main__":
    app.run()
