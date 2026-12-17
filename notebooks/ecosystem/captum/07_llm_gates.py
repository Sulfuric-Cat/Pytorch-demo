import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="captum/07 · LLM attribution and stochastic gates",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, tb, viz
    from torch_tour.ecosystem.captum import t07_llm_gates as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, tb, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo, topic):
    ta_name = mo.ui.dropdown(topic.NAMES, value="bob", label="name")
    ta_city = mo.ui.dropdown(topic.CITIES, value="tokyo", label="city")
    ta_method = mo.ui.dropdown(topic.PERTURBATION_METHODS, value="FeatureAblation", label="method")
    ta_baseline = mo.ui.dropdown(
        topic.BASELINE_CHOICES, value="other names and cities", label="baselines"
    )
    ta_trials = mo.ui.slider(1, 12, value=4, label="num_trials", show_value=True)
    mo.hstack([ta_name, ta_city, ta_method, ta_baseline, ta_trials], justify="start", gap=2)
    return ta_baseline, ta_city, ta_method, ta_name, ta_trials


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    ta_baseline,
    ta_city,
    ta_method,
    ta_name,
    ta_trials,
    topic,
    viz,
):
    _r = gui.run(
        topic.template_attribution,
        name=ta_name.value,
        city=ta_city.value,
        method=ta_method.value,
        baseline=ta_baseline.value,
        num_trials=ta_trials.value,
    )
    if isinstance(_r, Unavailable):
        _out = _r
    else:
        _parts = [
            mo.md(f"Prompt `{_r['prompt']}` → model answer `{_r['answer']}`"),
            gui.figure(
                viz.eco_interpret.token_bars(
                    list(_r["seq_attr"]),
                    list(_r["seq_attr"].values()),
                    title="seq_attr: log-probability of the answer, per template slot",
                )
            ),
        ]
        if _r["token_attr"] is not None:
            _parts.append(
                gui.figure(
                    viz.eco_interpret.token_matrix(
                        _r["token_attr"],
                        list(_r["seq_attr"]),
                        _r["output tokens"],
                        title="token_attr",
                    )
                )
            )
        _parts.append(
            mo.accordion(
                {
                    "Captum's own plots (LLMAttributionResult.plot_seq_attr / plot_token_attr)": mo.vstack(
                        [gui.figure(_r["seq figure"], dpi=60)]
                        + ([gui.figure(_r["token figure"], dpi=60)] if _r["token figure"] else [])
                    )
                }
            )
        )
        _parts.append(
            gui.facts(
                {
                    k: v
                    for k, v in _r.items()
                    if k not in ("seq_attr", "token_attr", "seq figure", "token figure")
                }
            )
        )
        _out = mo.vstack(_parts)
    gui.demo(
        topic.template_attribution,
        _out,
        note=(
            "The city decides the food, the name never does: the name scores zero with either "
            "baseline. The city's score depends on the baseline. The empty string asks what a "
            "sentence with a hole would predict, which this model never saw, so how much credit "
            "the city keeps then depends on how training went (anything from none to all of it)."
        ),
    )


@app.cell
def _(mo, topic):
    tk_name = mo.ui.dropdown(topic.NAMES, value="chen", label="name")
    tk_city = mo.ui.dropdown(topic.CITIES, value="lima", label="city")
    mo.hstack([tk_name, tk_city], justify="start", gap=2)
    return tk_city, tk_name


@app.cell
def _(Unavailable, gui, mo, tk_city, tk_name, topic, viz):
    _k = gui.run(topic.token_attribution, name=tk_name.value, city=tk_city.value)
    if isinstance(_k, Unavailable):
        _out = _k
    else:
        _out = mo.vstack(
            [
                mo.md(f"Prompt `{_k['prompt']}` → `{_k['answer']}`"),
                gui.figure(
                    viz.eco_interpret.token_bars(
                        _k["input tokens"],
                        _k["ablation seq_attr"].tolist(),
                        title="LLMAttribution(FeatureAblation), one character at a time",
                    )
                ),
                gui.figure(
                    viz.eco_interpret.token_bars(
                        _k["input tokens"],
                        _k["gradient seq_attr"].tolist(),
                        title="LLMGradientAttribution(LayerIntegratedGradients)",
                    )
                ),
                gui.figure(
                    viz.eco_interpret.token_matrix(
                        _k["gradient token_attr"], _k["input tokens"], _k["output tokens"]
                    )
                ),
                gui.facts({"|attribution| by part": _k["|attribution| by part"]}),
            ]
        )
    gui.demo(
        topic.token_attribution,
        _out,
        note=(
            "Ablation replaces one character at a time and gives the name's characters no "
            "credit: the answer never depends on the name. Integrated gradients gives them "
            "credit anyway, because its gradients along the path from the baseline are not zero "
            "even where the end result does not change. How the credit spreads over the city's "
            "characters depends on this small model's training."
        ),
    )


@app.cell
def _(gui, mo):
    hf_download = mo.ui.switch(value=False, label="download the model (about 270 MB)")
    hf_button = gui.run_button("Run")
    mo.hstack([hf_download, hf_button], justify="start", gap=2)
    return hf_button, hf_download


@app.cell
def _(Unavailable, gui, hf_button, hf_download, mo, topic):
    if hf_button.value:
        _h = gui.run(topic.pretrained_llm, download=hf_download.value)
        _out = (
            _h
            if isinstance(_h, Unavailable)
            else mo.vstack(
                [
                    gui.figure(_h["token figure"], dpi=70),
                    gui.facts({k: v for k, v in _h.items() if k != "token figure"}),
                ]
            )
        )
    else:
        _out = mo.md("*Nothing is downloaded until the switch is on and **Run** is pressed.*")
    gui.demo(topic.pretrained_llm, _out)


@app.cell
def _(gui, mo):
    g_type = mo.ui.dropdown(["BinaryConcrete", "Gaussian"], value="BinaryConcrete", label="gates")
    g_reg = mo.ui.dropdown([0.0, 0.005, 0.02, 0.1, 0.5], value=0.02, label="reg_weight")
    g_steps = mo.ui.slider(50, 600, step=50, value=300, label="steps", show_value=True)
    g_grouped = mo.ui.switch(value=False, label="pairs share a gate (mask)")
    g_button = gui.run_button("Train")
    mo.hstack([g_type, g_reg, g_steps, g_grouped, g_button], justify="start", gap=2)
    return g_button, g_grouped, g_reg, g_steps, g_type


@app.cell
def _(
    Unavailable,
    g_button,
    g_grouped,
    g_reg,
    g_steps,
    g_type,
    gui,
    mo,
    tb,
    topic,
    viz,
):
    def _render(records):
        _n = records[-1].gate_values.numel()
        _curves = {f"gate {i}": [float(r.gate_values[i]) for r in records] for i in range(_n)}
        _steps = [r.step for r in records]
        return gui.demo(
            topic.learn_gates,
            mo.vstack(
                [
                    mo.hstack(
                        [
                            gui.figure(
                                viz.eco_interpret.multi_line(
                                    _curves,
                                    x=_steps,
                                    xlabel="step",
                                    ylabel="gate value",
                                    markers=False,
                                    title="gate values",
                                )
                            ),
                            gui.figure(
                                viz.eco_interpret.multi_line(
                                    {
                                        "mse": [r.mse for r in records],
                                        "L0 term": [r.l0 for r in records],
                                    },
                                    x=_steps,
                                    xlabel="step",
                                    logy=True,
                                    markers=False,
                                    title="loss parts",
                                )
                            ),
                        ]
                    ),
                    gui.figure(
                        viz.eco_interpret.grouped_bars(
                            {
                                f"gate {i}": {
                                    "gate value": float(records[-1].gate_values[i]),
                                    "P(open)": float(records[-1].active_probs[i]),
                                }
                                for i in range(_n)
                            },
                            title=f"after {records[-1].step} steps; informative features: "
                            f"{topic.INFORMATIVE}",
                        )
                    ),
                ]
            ),
            note="Logged to TensorBoard under runs/captum-07.",
        )

    if g_button.value:
        _writer = tb.make_writer(topic.TOPIC.id)
        try:
            _steps = gui.run(
                topic.learn_gates,
                gate_type=g_type.value,
                reg_weight=g_reg.value,
                steps=g_steps.value,
                grouped=g_grouped.value,
                writer=_writer,
            )
            # Without captum gui.run returns the reason instead of a generator.
            if isinstance(_steps, Unavailable):
                raise _steps
            gui.live(_steps, _render, every=25)
        except Unavailable as _err:
            mo.output.replace(gui.demo(topic.learn_gates, _err))
        finally:
            _writer.close()
    else:
        mo.output.replace(gui.demo(topic.learn_gates, mo.md("*Press **Train** to run this demo.*")))


if __name__ == "__main__":
    app.run()
