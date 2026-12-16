import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="captum/02 · Perturbation-based attribution",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.captum import t02_perturbation as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    occ_index = mo.ui.slider(0, 63, value=0, label="validation image", show_value=True)
    occ_window = mo.ui.slider(1, 8, value=4, label="window", show_value=True)
    occ_stride = mo.ui.slider(1, 4, value=2, label="stride", show_value=True)
    occ_baseline = mo.ui.slider(0.0, 1.0, step=0.1, value=0.0, label="baseline", show_value=True)
    mo.hstack([occ_index, occ_window, occ_stride, occ_baseline], justify="start", gap=2)
    return occ_baseline, occ_index, occ_stride, occ_window


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    occ_baseline,
    occ_index,
    occ_stride,
    occ_window,
    topic,
    viz,
):
    _o = gui.run(
        topic.occlusion,
        index=occ_index.value,
        window=occ_window.value,
        stride=occ_stride.value,
        baseline=occ_baseline.value,
    )
    if isinstance(_o, Unavailable):
        _out = _o
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_interpret.attribution_maps(
                        {"occlusion": _o["attribution"]}, image=_o["image"], columns=2, panel=2.4
                    )
                ),
                gui.facts({k: v for k, v in _o.items() if k not in ("image", "attribution")}),
            ]
        )
    gui.demo(
        topic.occlusion,
        _out,
        note=(
            "Forward rows = window positions + 1. Captum refuses a stride larger than the "
            "window, so the demo lowers the stride to the window size in that case."
        ),
    )


@app.cell
def _(mo, topic):
    fa_index = mo.ui.slider(0, 63, value=0, label="validation image", show_value=True)
    fa_mask = mo.ui.dropdown(topic.MASKS, value="2x2 blocks", label="feature mask")
    mo.hstack([fa_index, fa_mask], justify="start", gap=2)
    return fa_index, fa_mask


@app.cell
def _(Unavailable, fa_index, fa_mask, gui, mo, topic, viz):
    _f = gui.run(topic.feature_ablation, index=fa_index.value, mask=fa_mask.value)
    if isinstance(_f, Unavailable):
        _out = _f
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_interpret.attribution_maps(
                        {"feature mask": _f["mask"], "ablation": _f["attribution"]},
                        image=_f["image"],
                        signed=["ablation"],
                        categorical=["feature mask"],
                        columns=3,
                        panel=2.2,
                    )
                ),
                gui.facts(
                    {k: v for k, v in _f.items() if k not in ("image", "mask", "attribution")}
                ),
            ]
        )
    gui.demo(
        topic.feature_ablation,
        _out,
        note="Pixels that share a color in the mask are removed together and share one score.",
    )


@app.cell
def _(gui, mo):
    tab_examples = mo.ui.slider(2, 32, value=8, label="examples", show_value=True)
    tab_samples = mo.ui.slider(20, 400, step=20, value=100, label="n_samples", show_value=True)
    tab_button = gui.run_button("Run the six methods")
    mo.hstack([tab_examples, tab_samples, tab_button], justify="start", gap=2)
    return tab_button, tab_examples, tab_samples


@app.cell
def _(Unavailable, gui, mo, tab_button, tab_examples, tab_samples, topic, viz):
    _t = (
        gui.run(topic.tabular_agreement, n_examples=tab_examples.value, n_samples=tab_samples.value)
        if tab_button.value
        else None
    )
    if _t is None:
        _out = mo.md("*Press the button to run this demo (a few seconds: exact Shapley values).*")
    elif isinstance(_t, Unavailable):
        _out = _t
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_interpret.grouped_bars(
                        {
                            f: {m: v[f] for m, v in _t["mean |attribution| per feature"].items()}
                            for f in _t["features"]
                        },
                        ylabel="mean |attribution|",
                        width=9,
                    )
                ),
                mo.hstack(
                    [
                        gui.figure(
                            viz.eco_interpret.matrix(
                                _t["correlation"],
                                _t["methods"],
                                _t["methods"],
                                title="correlation of attributions",
                            )
                        ),
                        gui.table(_t["rows"]),
                    ],
                    widths=[1, 1],
                ),
            ]
        )
    gui.demo(
        topic.tabular_agreement,
        _out,
        note=(
            "The three Shapley-style estimators, Lime and IG agree closely here. "
            "FeaturePermutation stands apart: it measures a different thing."
        ),
    )


@app.cell
def _(mo):
    lime_index = mo.ui.slider(0, 63, value=0, label="validation image", show_value=True)
    lime_samples = mo.ui.slider(25, 500, step=25, value=200, label="n_samples", show_value=True)
    lime_mask = mo.ui.dropdown(
        ["4x4 blocks", "rows", "columns", "quadrants"], value="4x4 blocks", label="superpixels"
    )
    mo.hstack([lime_index, lime_samples, lime_mask], justify="start", gap=2)
    return lime_index, lime_mask, lime_samples


@app.cell
def _(Unavailable, gui, lime_index, lime_mask, lime_samples, mo, topic, viz):
    _l = gui.run(
        topic.lime_surrogates,
        index=lime_index.value,
        n_samples=lime_samples.value,
        mask=lime_mask.value,
    )
    if isinstance(_l, Unavailable):
        _out = _l
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_interpret.attribution_maps(
                        _l["maps"], image=_l["image"], columns=7, shared_scale=True
                    )
                ),
                gui.table(_l["rows"]),
                mo.md(_l.get("note", "")),
            ]
        )
    gui.demo(
        topic.lime_surrogates,
        _out,
        note="One shared color scale: the SGD surrogates' shrunk coefficients look paler.",
    )


@app.cell
def _(mo):
    lb_index = mo.ui.slider(0, 63, value=0, label="validation image", show_value=True)
    lb_width = mo.ui.slider(0.05, 3.0, step=0.05, value=0.75, label="kernel width", show_value=True)
    lb_distance = mo.ui.dropdown(["cosine", "euclidean"], value="cosine", label="distance")
    mo.hstack([lb_index, lb_width, lb_distance], justify="start", gap=2)
    return lb_distance, lb_index, lb_width


@app.cell
def _(Unavailable, gui, lb_distance, lb_index, lb_width, mo, topic, viz):
    _b = gui.run(
        topic.lime_base,
        index=lb_index.value,
        kernel_width=lb_width.value,
        distance=lb_distance.value,
    )
    if isinstance(_b, Unavailable):
        _out = _b
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_interpret.attribution_maps(
                        {"LimeBase": _b["attribution"]}, image=_b["image"], columns=2, panel=2.4
                    )
                ),
                gui.facts({k: v for k, v in _b.items() if k not in ("image", "attribution")}),
            ]
        )
    gui.demo(topic.lime_base, _out)


@app.cell
def _(gui, mo):
    conv_button = gui.run_button("Run the estimators")
    mo.hstack([conv_button], justify="start")
    return (conv_button,)


@app.cell
def _(Unavailable, conv_button, gui, mo, topic, viz):
    if conv_button.value:
        _c = gui.run(topic.shapley_convergence)
        if isinstance(_c, Unavailable):
            _out = _c
        else:
            _series = {}
            _x = {}
            for _row in _c["rows"]:
                _series.setdefault(_row["method"], []).append(_row["mean |error|"])
                _x.setdefault(_row["method"], []).append(_row["forward rows per example"])
            _out = mo.vstack(
                [
                    gui.figure(
                        viz.eco_interpret.multi_line(
                            _series,
                            x=_x["KernelShap"],
                            xlabel="forward rows per example (KernelShap budget)",
                            ylabel="mean |error| vs exact",
                            logx=True,
                            logy=True,
                        )
                    ),
                    gui.table(_c["rows"]),
                ]
            )
    else:
        _out = mo.md("*Press the button to run this demo.*")
    gui.demo(
        topic.shapley_convergence,
        _out,
        note="Both errors fall as the budget grows; each point is one random run, so the curves are noisy.",
    )


@app.cell
def _(mo):
    ks_features = mo.ui.slider(3, 16, value=6, label="features M", show_value=True)
    ks_features
    return (ks_features,)


@app.cell
def _(Unavailable, gui, ks_features, mo, topic, viz):
    _k = gui.run(topic.kernel_shap_samples, n_features=ks_features.value)
    if isinstance(_k, Unavailable):
        _out = _k
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        {str(s): c for s, c in zip(_k["coalition size"], _k["count"], strict=True)},
                        ylabel="draws",
                        title="coalition sizes drawn by KernelShap",
                    )
                ),
                gui.facts({k: v for k, v in _k.items() if k not in ("coalition size", "count")}),
            ]
        )
    gui.demo(topic.kernel_shap_samples, _out)


if __name__ == "__main__":
    app.run()
