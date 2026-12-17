import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="torchao/05 · Float8 training")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchao import t05_float8 as topic
    from torch_tour.tb import make_writer
    from torch_tour.training import history

    return gui, history, make_writer, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo, topic, viz):
    _r = gui.run(topic.float8_formats)
    gui.demo(
        topic.float8_formats,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_ao.number_lines(
                        {"float8_e4m3fn": _r["e4m3 values"], "float8_e5m2": _r["e5m2 values"]},
                        marks={"1.0": 1.0, "448": 448.0},
                    )
                ),
                gui.table(_r["rows"]),
                mo.md("**Casting without a scale**"),
                gui.table(_r["casts"]),
            ]
        ),
        note="e4m3 has more mantissa (finer steps), e5m2 more exponent (wider range): the "
        "tensorwise recipe uses e4m3 for weights and activations and e5m2 for gradients. In "
        "this torch build a cast to e4m3fn saturates at 448, while e5m2 overflows to inf.",
    )


@app.cell
def _(mo):
    spread = mo.ui.slider(
        1.0, 10.0, step=0.5, value=6.0, label="decades between rows", show_value=True
    )
    fmt = mo.ui.dropdown(["float8_e4m3fn", "float8_e5m2"], value="float8_e4m3fn", label="format")
    mo.hstack([spread, fmt], justify="start", gap=2)
    return fmt, spread


@app.cell
def _(fmt, gui, mo, spread, topic, viz):
    _r = gui.run(topic.scaling, spread=spread.value, dtype_name=fmt.value)
    gui.demo(
        topic.scaling,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_ao.per_row_lines(
                        _r["row magnitude"],
                        _r["SQNR per row (dB, clipped to [-10, 60])"],
                        xlabel="row magnitude",
                        ylabel="SQNR per row (dB)",
                    )
                ),
                gui.facts(
                    {
                        "overall SQNR dB": _r["overall SQNR dB"],
                        "zeros (underflow)": _r["zeros after the roundtrip (underflow)"],
                    }
                ),
            ]
        ),
        note="Without a scale, small rows underflow and large ones saturate. A tensorwise "
        "scale fixes the large rows but pushes the small ones below the smallest float8 "
        "number; a rowwise scale gives every row the same precision.",
    )


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.recipes)
    gui.demo(
        topic.recipes,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                gui.table(_r["cast configs"]),
                gui.table(_r["gemm configs"]),
                gui.facts(
                    {k: v for k, v in _r.items() if k not in ("cast configs", "gemm configs")}
                ),
            ]
        ),
    )


@app.cell
def _(mo):
    recipe = mo.ui.dropdown(
        ["tensorwise", "rowwise", "rowwise_with_gw_hp"], value="tensorwise", label="recipe"
    )
    keep_head = mo.ui.switch(value=True, label="keep the head in float32")
    mo.hstack([recipe, keep_head], justify="start", gap=2)
    return keep_head, recipe


@app.cell
def _(gui, keep_head, mo, recipe, topic):
    _r = gui.run(topic.convert_and_compare, recipe=recipe.value, keep_head=keep_head.value)
    gui.demo(
        topic.convert_and_compare,
        _r
        if not isinstance(_r, dict)
        else mo.vstack([gui.table(_r["modules"]), gui.facts(_r["facts"])]),
    )


@app.cell
def _(gui, mo):
    f8_steps = mo.ui.slider(20, 400, step=20, value=120, label="steps", show_value=True)
    f8_recipe = mo.ui.dropdown(
        ["tensorwise", "rowwise", "rowwise_with_gw_hp"], value="tensorwise", label="recipe"
    )
    f8_button = gui.run_button("Train float32 and float8")
    mo.hstack([f8_steps, f8_recipe, f8_button], justify="start", gap=2)
    return f8_button, f8_recipe, f8_steps


@app.cell
def _(
    f8_button,
    f8_recipe,
    f8_steps,
    gui,
    history,
    make_writer,
    mo,
    topic,
    viz,
):
    def _train():
        def render(records):
            cols = history(records)
            return mo.hstack(
                [
                    gui.figure(
                        viz.line_chart(
                            {"float8": cols["loss"], "float32": cols["float32 loss"]},
                            x=cols["step"],
                            ylabel="training loss",
                            logy=True,
                        )
                    ),
                    gui.figure(
                        viz.line_chart(
                            {
                                "float8 step": cols["float8 step ms"],
                                "float32 step": cols["float32 step ms"],
                            },
                            x=cols["step"],
                            ylabel="ms per step on this CPU",
                        )
                    ),
                ]
            )

        records = gui.live(
            topic.float8_training(
                steps=f8_steps.value, recipe=f8_recipe.value, writer=make_writer(topic.TOPIC.id)
            ),
            render,
            every=20,
        )
        if not records:
            return mo.md("*No steps ran.*")
        final = records[-1].metrics
        return mo.vstack(
            [render(records), gui.facts({k: v for k, v in final.items() if "accuracy" in k})]
        )

    gui.demo(
        topic.float8_training,
        _train() if f8_button.value else mo.md("*Press the button to run this demo.*"),
        note="The two loss curves nearly overlap: float8 with good scaling trains like "
        "float32. The step times show the other half of the story: emulated on a CPU, "
        "float8 is slower; the speed-up needs FP8 tensor cores (next demo).",
    )


@app.cell
def _(gui):
    speed_button = gui.run_button("Time bfloat16 against float8 on the GPU")
    speed_button
    return (speed_button,)


@app.cell
def _(gui, mo, speed_button, topic):
    gui.demo(
        topic.float8_speed,
        gui.facts(gui.run(topic.float8_speed))
        if speed_button.value
        else mo.md("*Press the button to run this demo.*"),
    )


if __name__ == "__main__":
    app.run()
