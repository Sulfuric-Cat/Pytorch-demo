import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/30 · Automatic mixed precision")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, tb, viz
    from torch_tour.core import t30_amp as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, tb, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, topic):
    gui.demo(
        topic.autocast_state,
        gui.facts(gui.run(topic.autocast_state)),
        note=(
            "Pass the device type to the queries. Without one, `is_autocast_enabled()` asks "
            "about CUDA, so it answers False inside a CPU region."
        ),
    )


@app.cell
def _(gui, mo, topic):
    _h = gui.run(topic.under_the_hood)
    gui.demo(
        topic.under_the_hood,
        mo.vstack([gui.table(_h["steps"]), gui.facts({"state restored": _h["state restored"]})]),
    )


@app.cell
def _(mo):
    gallery_dtype = mo.ui.dropdown(
        ["default", "bfloat16", "float16"], value="default", label="autocast dtype"
    )
    gallery_dtype
    return (gallery_dtype,)


@app.cell
def _(gallery_dtype, gui, mo, topic):
    _g = gui.run(topic.op_gallery, dtype=gallery_dtype.value)
    _counts = {}
    for _row in _g["rows"]:
        _counts[_row["measured"]] = _counts.get(_row["measured"], 0) + 1
    gui.demo(
        topic.op_gallery,
        mo.vstack(
            [
                gui.facts(
                    {
                        "device": _g["device"],
                        "autocast dtype": _g["autocast dtype"],
                        **{f"ops that {k}": v for k, v in _counts.items()},
                        "rows that agree with the docs": sum(r["agrees"] for r in _g["rows"]),
                    }
                ),
                gui.table(_g["rows"], page_size=40),
            ]
        ),
        note=(
            "Each op is run three times inside the region (float32 inputs, low-precision "
            "inputs, one input of each) and once with mixed inputs outside it. On CPU, softmax, "
            "exp and the norms are *not* on the float32 list: they run in whatever dtype "
            "arrives. On a GPU this table changes."
        ),
    )


@app.cell
def _(mo):
    reference_device = mo.ui.dropdown(["cpu", "cuda", "xpu"], value="cpu", label="device type")
    reference_device
    return (reference_device,)


@app.cell
def _(gui, reference_device, topic):
    gui.demo(
        topic.op_reference,
        gui.facts(gui.run(topic.op_reference, device_type=reference_device.value)),
        note="Copied from the docs' Autocast Op Reference; the XPU lists are marked experimental there.",
    )


@app.cell
def _(mo):
    trace_dtype = mo.ui.dropdown(["bfloat16", "float16"], value="bfloat16", label="autocast dtype")
    trace_batch = mo.ui.slider(1, 64, value=16, label="batch", show_value=True)
    mo.hstack([trace_dtype, trace_batch], justify="start", gap=2)
    return trace_batch, trace_dtype


@app.cell
def _(gui, mo, topic, trace_batch, trace_dtype, viz):
    _t = gui.run(topic.trace_model, dtype=trace_dtype.value, batch=trace_batch.value)
    gui.demo(
        topic.trace_model,
        mo.vstack(
            [
                mo.mermaid(
                    viz.training.dtype_flow_mermaid(_t["rows"], final=f"loss:{_t['loss dtype']}")
                ),
                gui.figure(
                    viz.training.grouped_bars(
                        {
                            "float32": [r["bytes in float32"] for r in _t["rows"]],
                            "autocast": [r["output bytes"] for r in _t["rows"]],
                        },
                        [r["layer"] for r in _t["rows"]],
                        ylabel="activation bytes",
                        logy=True,
                    )
                ),
                gui.facts({k: v for k, v in _t.items() if k != "rows"}),
            ]
        ),
        note=(
            "Boxes are colored by output dtype. Every activation in a half-size dtype takes half "
            "the bytes (log scale above). The float32 island around the LayerNorm ends at the "
            "next Linear."
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.nesting, gui.facts(gui.run(topic.nesting)))


@app.cell
def _(mo):
    cache_calls = mo.ui.slider(1, 8, value=3, label="calls in one region", show_value=True)
    cache_calls
    return (cache_calls,)


@app.cell
def _(cache_calls, gui, topic):
    gui.demo(topic.weight_cache, gui.facts(gui.run(topic.weight_cache, calls=cache_calls.value)))


@app.cell
def _(gui, mo, topic):
    _c = gui.run(topic.custom_function)
    _rows = [{"variant": k, **v} for k, v in _c.items() if isinstance(v, dict)]
    gui.demo(
        topic.custom_function,
        mo.vstack(
            [
                gui.table(_rows),
                gui.facts({k: v for k, v in _c.items() if not isinstance(v, dict)}),
            ]
        ),
        note=(
            "With cast_inputs, forward and backward run in float32 with autocast off. Without, "
            "both see the region's state, and custom_bwd restores it for backward."
        ),
    )


@app.cell
def _(mo):
    range_power = mo.ui.slider(0, 24, value=16, label="scale = 2**", show_value=True)
    range_power
    return (range_power,)


@app.cell
def _(gui, mo, range_power, topic, viz):
    _r = gui.run(topic.float16_range, scale_power=range_power.value)
    gui.demo(
        topic.float16_range,
        mo.vstack(
            [
                gui.figure(
                    viz.training.curves(
                        _r["relative error"],
                        x=_r["log10 magnitude"],
                        xlabel="log10 |value|",
                        ylabel="relative error (1 = lost)",
                        yscale="log",
                        marks=_r["marks"],
                        width=8.0,
                    )
                ),
                gui.facts(
                    {
                        k: v
                        for k, v in _r.items()
                        if k not in ("log10 magnitude", "relative error", "marks")
                    }
                ),
            ]
        ),
        note=(
            "Left of the subnormal line float16 returns 0; right of the max line it returns inf. "
            "Scaling shifts the usable window to the left by the scale's power of ten, so values "
            "above max / scale now overflow: GradScaler lowers the scale when that happens."
        ),
    )


@app.cell
def _(mo):
    under_factor = mo.ui.dropdown(
        {"1e-2": 1e-2, "1e-4": 1e-4, "1e-6": 1e-6, "1e-8": 1e-8},
        value="1e-6",
        label="loss multiplied by",
    )
    under_power = mo.ui.slider(0, 24, value=16, label="loss scale = 2**", show_value=True)
    mo.hstack([under_factor, under_power], justify="start", gap=2)
    return under_factor, under_power


@app.cell
def _(gui, mo, topic, under_factor, under_power):
    _u = gui.run(
        topic.underflow_in_backward,
        loss_factor=under_factor.value,
        scale_power=under_power.value,
    )
    gui.demo(
        topic.underflow_in_backward,
        mo.vstack([gui.table(_u["rows"]), gui.facts({"gradient dtype": _u["gradient dtype"]})]),
        note=(
            "Fractions of gradient entries that are exactly zero. With the loss multiplied by "
            "1e-2 nothing underflows; at 1e-6 everything does unless the loss is scaled."
        ),
    )


@app.cell
def _(mo):
    scaler_init = mo.ui.dropdown(
        {"2**10": 1024.0, "2**16": 65536.0}, value="2**10", label="init_scale"
    )
    scaler_interval = mo.ui.slider(1, 6, value=3, label="growth_interval", show_value=True)
    scaler_inf = mo.ui.slider(1, 12, value=4, label="overflow at step", show_value=True)
    mo.hstack([scaler_init, scaler_interval, scaler_inf], justify="start", gap=2)
    return scaler_inf, scaler_init, scaler_interval


@app.cell
def _(gui, mo, scaler_inf, scaler_init, scaler_interval, topic, viz):
    _s = gui.run(
        topic.scaler_steps,
        init_scale=scaler_init.value,
        growth_interval=scaler_interval.value,
        inf_at=scaler_inf.value,
        steps=12,
    )
    _skipped = [r["step"] for r in _s["rows"] if r["optimizer step skipped"]]
    gui.demo(
        topic.scaler_steps,
        mo.vstack(
            [
                gui.figure(
                    viz.training.curves(
                        {"scale used": [r["scale used"] for r in _s["rows"]]},
                        x=[r["step"] for r in _s["rows"]],
                        ylabel="scale",
                        yscale="log",
                        marks={"skipped step": _skipped},
                        height=2.8,
                    )
                ),
                gui.table(_s["rows"]),
                gui.facts({k: v for k, v in _s.items() if k != "rows"}),
            ]
        ),
        note=(
            "The overflow step is skipped (weights unchanged) and the scale halves; after "
            "`growth_interval` clean steps it doubles."
        ),
    )


@app.cell
def _(gui, viz):
    def amp_curves(records, scale=False):
        """Loss, accuracy and weight gap of the float32 and the mixed-precision twin."""
        _panels = {
            "loss": {
                "float32": [r.loss_float32 for r in records],
                "autocast": [r.loss_autocast for r in records],
            },
            "batch accuracy": {
                "float32": [r.accuracy_float32 for r in records],
                "autocast": [r.accuracy_autocast for r in records],
            },
            "max |weight difference|": {"gap": [r.weight_gap for r in records]},
        }
        if scale:
            _panels["loss scale"] = {"scale": [r.scale for r in records]}
        return gui.figure(viz.training.curve_panels(_panels, columns=2, log=["loss"]))

    return (amp_curves,)


@app.cell
def _(gui, mo):
    amp_dtype = mo.ui.dropdown(["bfloat16", "float16"], value="bfloat16", label="autocast dtype")
    amp_steps = mo.ui.slider(50, 600, step=50, value=200, label="steps", show_value=True)
    amp_button = gui.run_button("Train both")
    mo.hstack([amp_dtype, amp_steps, amp_button], justify="start", gap=2)
    return amp_button, amp_dtype, amp_steps


@app.cell
def _(amp_button, amp_curves, amp_dtype, amp_steps, gui, mo, tb, topic):
    def _render(records):
        return gui.demo(
            topic.autocast_training,
            amp_curves(records),
            note=(
                "The two loss curves lie on top of each other although the weights drift apart: "
                "rounding sends the runs down slightly different but equally good paths. "
                "Logged to TensorBoard under `runs/core-30`."
            ),
        )

    if amp_button.value:
        _writer = tb.make_writer(topic.TOPIC.id)
        gui.live(
            topic.autocast_training(steps=amp_steps.value, dtype=amp_dtype.value, writer=_writer),
            _render,
            every=20,
        )
        _writer.close()
    else:
        mo.output.replace(
            gui.demo(topic.autocast_training, mo.md("*Press **Train both** to run this demo.*"))
        )


@app.cell
def _(gui, mo):
    scaler_steps_slider = mo.ui.slider(50, 600, step=50, value=200, label="steps", show_value=True)
    scaler_button = gui.run_button("Train with GradScaler")
    mo.hstack([scaler_steps_slider, scaler_button], justify="start", gap=2)
    return scaler_button, scaler_steps_slider


@app.cell
def _(
    Unavailable,
    amp_curves,
    gui,
    mo,
    scaler_button,
    scaler_steps_slider,
    tb,
    topic,
):
    def _render(records):
        return gui.demo(topic.gradscaler_training, amp_curves(records, scale=True))

    if scaler_button.value:
        _steps = gui.run(topic.gradscaler_training, steps=scaler_steps_slider.value)
        if isinstance(_steps, Unavailable):
            mo.output.replace(gui.demo(topic.gradscaler_training, _steps))
        else:
            _writer = tb.make_writer(topic.TOPIC.id, run="gradscaler")
            try:
                gui.live(
                    topic.gradscaler_training(steps=scaler_steps_slider.value, writer=_writer),
                    _render,
                    every=20,
                )
            finally:
                _writer.close()
    else:
        mo.output.replace(
            gui.demo(
                topic.gradscaler_training,
                mo.md("*Press **Train with GradScaler** to run this demo (needs an accelerator).*"),
            )
        )


@app.cell
def _(mo):
    cmp_dtype = mo.ui.dropdown(["bfloat16", "float16"], value="bfloat16", label="autocast dtype")
    cmp_batch = mo.ui.slider(8, 256, step=8, value=64, label="batch", show_value=True)
    cmp_width = mo.ui.dropdown([128, 256, 512, 1024], value=512, label="width")
    mo.hstack([cmp_dtype, cmp_batch, cmp_width], justify="start", gap=2)
    return cmp_batch, cmp_dtype, cmp_width


@app.cell
def _(cmp_batch, cmp_dtype, cmp_width, gui, topic):
    gui.demo(
        topic.float32_vs_autocast,
        gui.facts(
            gui.run(
                topic.float32_vs_autocast,
                dtype=cmp_dtype.value,
                batch=cmp_batch.value,
                width=cmp_width.value,
            )
        ),
        note="Memory is exact (from the dtypes); the timings are one noisy measurement.",
    )


if __name__ == "__main__":
    app.run()
