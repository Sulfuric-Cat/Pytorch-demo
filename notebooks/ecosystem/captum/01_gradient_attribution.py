import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="captum/01 · Gradient-based attribution",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.captum import t01_gradient_attribution as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(Unavailable, gui, mo, topic, viz):
    _h = gui.run(topic.class_hierarchy)
    if isinstance(_h, Unavailable):
        _out = _h
    else:
        _out = mo.vstack(
            [
                mo.mermaid(
                    viz.eco_interpret.class_tree_mermaid(_h["edges"], highlight=_h["base classes"])
                ),
                gui.table(_h["rows"], page_size=10),
            ]
        )
    gui.demo(
        topic.class_hierarchy,
        _out,
        note=(
            "The five documented base classes are outlined. Layer and neuron methods inherit "
            "from two parents: the family (what is explained) and the technique (how)."
        ),
    )


@app.cell
def _(mo, topic):
    gallery_index = mo.ui.slider(0, 63, value=0, label="validation image", show_value=True)
    gallery_target = mo.ui.dropdown(
        ["predicted", *topic.CLASSES], value="predicted", label="explain class"
    )
    mo.hstack([gallery_index, gallery_target], justify="start", gap=2)
    return gallery_index, gallery_target


@app.cell
def _(Unavailable, gallery_index, gallery_target, gui, mo, topic, viz):
    _g = gui.run(topic.gradient_gallery, index=gallery_index.value, target=gallery_target.value)
    if isinstance(_g, Unavailable):
        _out = _g
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_interpret.attribution_maps(_g["maps"], image=_g["image"], columns=6)
                ),
                gui.table(_g["rows"]),
                gui.facts({k: v for k, v in _g.items() if k not in ("image", "maps", "rows")}),
            ]
        )
    gui.demo(
        topic.gradient_gallery,
        _out,
        note=(
            "Red raises the explained class score, blue lowers it; each panel has its own scale. "
            "Saliency is an absolute value, so it is never blue. Explain a class the model did "
            "not predict to see what argues against it."
        ),
    )


@app.cell
def _(mo, topic):
    ig_index = mo.ui.slider(0, 63, value=0, label="validation image", show_value=True)
    ig_baseline = mo.ui.dropdown(topic.BASELINES, value="zeros", label="baseline")
    ig_steps = mo.ui.slider(2, 128, value=32, label="n_steps", show_value=True)
    ig_method = mo.ui.dropdown(
        ["gausslegendre", "riemann_left", "riemann_right", "riemann_middle", "riemann_trapezoid"],
        value="gausslegendre",
        label="method",
    )
    mo.hstack([ig_index, ig_baseline, ig_steps, ig_method], justify="start", gap=2)
    return ig_baseline, ig_index, ig_method, ig_steps


@app.cell
def _(
    Unavailable,
    gui,
    ig_baseline,
    ig_index,
    ig_method,
    ig_steps,
    mo,
    topic,
    viz,
):
    _ig = gui.run(
        topic.integrated_gradients,
        index=ig_index.value,
        baseline=ig_baseline.value,
        n_steps=ig_steps.value,
        method=ig_method.value,
    )
    if isinstance(_ig, Unavailable):
        _out = _ig
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_interpret.attribution_maps(
                        {"baseline": _ig["baseline"], "attribution": _ig["attribution"]},
                        image=_ig["image"],
                        signed=["attribution"],
                        columns=3,
                    )
                ),
                gui.figure(
                    viz.eco_interpret.multi_line(
                        _ig["|delta| by rule"],
                        x=_ig["steps"],
                        xlabel="n_steps",
                        ylabel="|convergence delta|",
                        logx=True,
                        logy=True,
                        title="How fast each integration rule reaches completeness",
                    )
                ),
                gui.facts(
                    {
                        k: v
                        for k, v in _ig.items()
                        if k not in ("image", "baseline", "attribution", "steps", "|delta| by rule")
                    }
                ),
            ]
        )
    gui.demo(
        topic.integrated_gradients,
        _out,
        note=(
            "The sum of the attributions approaches F(image) - F(baseline) as n_steps grows. "
            "A different baseline asks a different question: compared with a blurred copy, "
            "only the edges of the shape matter."
        ),
    )


@app.cell
def _(mo):
    shap_index = mo.ui.slider(0, 63, value=0, label="validation image", show_value=True)
    shap_baselines = mo.ui.slider(1, 32, value=8, label="baselines", show_value=True)
    shap_samples = mo.ui.slider(5, 100, step=5, value=20, label="n_samples", show_value=True)
    shap_stdevs = mo.ui.slider(0.0, 0.5, step=0.05, value=0.1, label="stdevs", show_value=True)
    mo.hstack([shap_index, shap_baselines, shap_samples, shap_stdevs], justify="start", gap=2)
    return shap_baselines, shap_index, shap_samples, shap_stdevs


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    shap_baselines,
    shap_index,
    shap_samples,
    shap_stdevs,
    topic,
    viz,
):
    _s = gui.run(
        topic.shap_baselines,
        index=shap_index.value,
        n_baselines=shap_baselines.value,
        n_samples=shap_samples.value,
        stdevs=shap_stdevs.value,
    )
    if isinstance(_s, Unavailable):
        _out = _s
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_interpret.attribution_maps(
                        {"DeepLiftShap": _s["DeepLiftShap"], "GradientShap": _s["GradientShap"]},
                        image=_s["image"],
                        columns=3,
                    )
                ),
                gui.figure(
                    viz.eco_interpret.image_strip(_s["baselines"][:16], columns=8, panel=0.8)
                ),
                gui.figure(
                    viz.eco_interpret.histogram(
                        {
                            "DeepLiftShap (per baseline)": _s[
                                "DeepLiftShap deltas (one per baseline)"
                            ].tolist(),
                            "GradientShap (per sample)": _s[
                                "GradientShap deltas (one per sample)"
                            ].tolist(),
                        },
                        bins=20,
                        xlabel="convergence delta",
                    )
                ),
                gui.facts(
                    {
                        k: v
                        for k, v in _s.items()
                        if k
                        not in (
                            "image",
                            "baselines",
                            "DeepLiftShap",
                            "GradientShap",
                            "DeepLiftShap deltas (one per baseline)",
                            "GradientShap deltas (one per sample)",
                        )
                    }
                ),
            ]
        )
    gui.demo(
        topic.shap_baselines,
        _out,
        note=(
            "The strip shows the baselines (training images). Both methods explain the score "
            "relative to the average over these references."
        ),
    )


@app.cell
def _(mo):
    lrp_index = mo.ui.slider(0, 63, value=0, label="validation image", show_value=True)
    lrp_index
    return (lrp_index,)


@app.cell
def _(Unavailable, gui, lrp_index, mo, topic, viz):
    _l = gui.run(topic.lrp_rules_compared, index=lrp_index.value)
    if isinstance(_l, Unavailable):
        _out = _l
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_interpret.attribution_maps(_l["maps"], image=_l["image"], columns=5)
                ),
                gui.table(_l["rows"]),
            ]
        )
    gui.demo(
        topic.lrp_rules_compared,
        _out,
        note="The rules differ in how much relevance reaches the input and how noisy it looks.",
    )


if __name__ == "__main__":
    app.run()
