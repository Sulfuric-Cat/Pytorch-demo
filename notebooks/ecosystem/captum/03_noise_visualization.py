import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="captum/03 · NoiseTunnel, baselines and visualization",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.captum import t03_noise_visualization as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    nt_index = mo.ui.slider(0, 63, value=0, label="validation image", show_value=True)
    nt_base = mo.ui.dropdown(
        ["Saliency", "IntegratedGradients", "InputXGradient"], value="Saliency", label="method"
    )
    nt_samples = mo.ui.slider(1, 50, value=20, label="nt_samples", show_value=True)
    nt_stdevs = mo.ui.slider(0.0, 0.6, step=0.05, value=0.2, label="stdevs", show_value=True)
    mo.hstack([nt_index, nt_base, nt_samples, nt_stdevs], justify="start", gap=2)
    return nt_base, nt_index, nt_samples, nt_stdevs


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    nt_base,
    nt_index,
    nt_samples,
    nt_stdevs,
    topic,
    viz,
):
    _n = gui.run(
        topic.noise_tunnel,
        index=nt_index.value,
        base=nt_base.value,
        nt_samples=nt_samples.value,
        stdevs=nt_stdevs.value,
    )
    if isinstance(_n, Unavailable):
        _out = _n
    else:
        _out = mo.vstack(
            [
                gui.figure(viz.eco_interpret.attribution_maps(_n["maps"], image=_n["image"])),
                gui.facts({k: v for k, v in _n.items() if k not in ("image", "maps")}),
            ]
        )
    gui.demo(
        topic.noise_tunnel,
        _out,
        note=(
            "smoothgrad_sq and vargrad are never negative. With stdevs = 0 every noisy copy "
            "equals the input, so smoothgrad equals the plain map and vargrad is zero."
        ),
    )


@app.cell
def _(mo):
    bl_index = mo.ui.slider(0, 63, value=0, label="validation image", show_value=True)
    bl_index
    return (bl_index,)


@app.cell
def _(Unavailable, bl_index, gui, mo, topic, viz):
    _b = gui.run(topic.baseline_gallery, index=bl_index.value)
    if isinstance(_b, Unavailable):
        _out = _b
    else:
        _out = mo.vstack(
            [
                gui.figure(viz.eco_interpret.attribution_maps(_b["maps"], image=_b["image"])),
                gui.table(_b["rows"]),
            ]
        )
    gui.demo(
        topic.baseline_gallery,
        _out,
        note=(
            "The attributions add up to F(image) - F(baseline): a baseline the model already "
            "scores high (the blurred bar) leaves little to explain."
        ),
    )


@app.cell
def _(gui, mo, topic):
    _p = gui.run(topic.product_baselines)
    gui.demo(
        topic.product_baselines,
        _p
        if not isinstance(_p, dict)
        else mo.vstack(
            [
                gui.table([{"combination": k, "draws": v} for k, v in _p["combinations"].items()]),
                gui.facts({k: v for k, v in _p.items() if k != "combinations"}),
            ]
        ),
        note="City and country are one key, so 'Paris / Peru' can never be drawn.",
    )


@app.cell
def _(mo):
    text_n = mo.ui.slider(1, 12, value=4, label="sentences", show_value=True)
    text_steps = mo.ui.slider(5, 100, step=5, value=50, label="n_steps", show_value=True)
    mo.hstack([text_n, text_steps], justify="start", gap=2)
    return text_n, text_steps


@app.cell
def _(Unavailable, gui, mo, text_n, text_steps, topic, viz):
    _t = gui.run(topic.text_attribution, n_sentences=text_n.value, n_steps=text_steps.value)
    if isinstance(_t, Unavailable):
        _out = _t
    else:
        _out = mo.vstack(
            [
                mo.Html(_t["html"]),
                gui.figure(
                    viz.eco_interpret.token_bars(
                        _t["sentences"][0],
                        _t["per-word attribution"][0].tolist(),
                        title="first sentence, attribution to the predicted class",
                    )
                ),
                gui.facts(
                    {
                        k: v
                        for k, v in _t.items()
                        if k not in ("html", "sentences", "per-word attribution")
                    }
                ),
            ]
        )
    gui.demo(
        topic.text_attribution,
        _out,
        note=(
            "Green words push toward the predicted label in the table; neutral words stay "
            "near zero. The table is Captum's visualize_text output."
        ),
    )


@app.cell
def _(mo, topic):
    vis_index = mo.ui.slider(0, 63, value=0, label="validation image", show_value=True)
    vis_method = mo.ui.dropdown(topic.IMAGE_METHODS, value="blended_heat_map", label="method")
    vis_sign = mo.ui.dropdown(topic.SIGNS, value="all", label="sign")
    mo.hstack([vis_index, vis_method, vis_sign], justify="start", gap=2)
    return vis_index, vis_method, vis_sign


@app.cell
def _(Unavailable, gui, mo, topic, vis_index, vis_method, vis_sign):
    _v = gui.run(
        topic.image_visualization,
        index=vis_index.value,
        method=vis_method.value,
        sign=vis_sign.value,
    )
    if isinstance(_v, Unavailable):
        _out = _v
    else:
        _single = (
            gui.figure(_v["figure"], dpi=110)
            if _v["figure"] is not None
            else mo.callout(mo.md(f"Captum refused: {_v['refused']}"), kind="info")
        )
        _out = mo.vstack(
            [
                _single,
                gui.figure(_v["multiple"], dpi=90),
                gui.facts(
                    {k: v for k, v in _v.items() if k not in ("figure", "multiple", "refused")}
                ),
            ]
        )
    gui.demo(
        topic.image_visualization,
        _out,
        note=(
            "Captum's own colors: green positive, red negative. masked_image and "
            "alpha_scaling refuse sign='all', because a mask or an opacity cannot be negative."
        ),
    )


@app.cell
def _(mo):
    ts_method = mo.ui.dropdown(
        ["overlay_individual", "overlay_combined", "colored_graph"],
        value="overlay_individual",
        label="method",
    )
    ts_index = mo.ui.slider(0, 63, value=0, label="validation signal", show_value=True)
    mo.hstack([ts_method, ts_index], justify="start", gap=2)
    return ts_index, ts_method


@app.cell
def _(Unavailable, gui, mo, topic, ts_index, ts_method):
    _s = gui.run(topic.timeseries_visualization, method=ts_method.value, index=ts_index.value)
    if isinstance(_s, Unavailable):
        _out = _s
    else:
        _out = mo.vstack(
            [
                gui.figure(_s["figure"], dpi=100),
                gui.facts({k: v for k, v in _s.items() if k != "figure"}),
            ]
        )
    gui.demo(
        topic.timeseries_visualization,
        _out,
        note="The shading (or line color) marks the time steps that decide the class.",
    )


if __name__ == "__main__":
    app.run()
