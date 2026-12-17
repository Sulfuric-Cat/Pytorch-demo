import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchao/01 · Post-training quantization with `quantize_`",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchao import t01_quantize as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo):
    repeats = mo.ui.slider(5, 50, step=5, value=20, label="timing repeats", show_value=True)
    gallery_button = gui.run_button("Quantize with every config")
    mo.hstack([repeats, gallery_button], justify="start", gap=2)
    return gallery_button, repeats


@app.cell
def _(Unavailable, gallery_button, gui, mo, repeats, topic, viz):
    def _gallery():
        rows = gui.run(topic.config_gallery, repeats=repeats.value)
        if isinstance(rows, Unavailable):
            return rows
        return mo.vstack(
            [
                gui.figure(
                    viz.eco_ao.scorecard(
                        rows,
                        baseline="float32 (no quantization)",
                        title="float32 versus quantized: the same trained classifier",
                    )
                ),
                gui.table(rows),
            ]
        )

    gui.demo(
        topic.config_gallery,
        _gallery() if gallery_button.value else mo.md("*Press the button to run this demo.*"),
        note="Size drops about 4× for every 8-bit format. The int4 rows are not smaller: the "
        "`unpacked_to_int8` format keeps one int4 value per byte (packed formats need a "
        "kernel library this CPU build lacks), and group-wise scales add bytes. On a CPU "
        "most configs are not faster either; the speed-ups come from GPU kernels or from "
        "torch.compile (last demo).",
    )


@app.cell
def _(mo, topic):
    inspect_config = mo.ui.dropdown(
        list(topic.INSPECTABLE), value="Int8WeightOnlyConfig", label="config"
    )
    out_rows = mo.ui.slider(2, 16, value=8, label="output channels", show_value=True)
    mo.hstack([inspect_config, out_rows], justify="start", gap=2)
    return inspect_config, out_rows


@app.cell
def _(gui, inspect_config, mo, out_rows, topic, viz):
    _r = gui.run(
        topic.inside_a_quantized_weight, config_name=inspect_config.value, rows=out_rows.value
    )
    gui.demo(
        topic.inside_a_quantized_weight,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_ao.tensor_panels(
                        {
                            "original weight": _r["original"],
                            **{f"{k} (stored)": v for k, v in _r["parts"].items()},
                            "dequantize()": _r["dequantized"],
                            "dequantized - original": _r["error"],
                        },
                        columns=3,
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        ),
        note="`qdata` holds the small codes and `scale` (and `zero_point`) one value per "
        "block; `block_size` says how big a block is. `dequantize()` multiplies them back.",
    )


@app.cell
def _(mo):
    bits = mo.ui.slider(2, 8, value=4, label="intx bits", show_value=True)
    group = mo.ui.dropdown({"8": 8, "16": 16, "32": 32}, value="16", label="group size")
    mo.hstack([bits, group], justify="start", gap=2)
    return bits, group


@app.cell
def _(bits, group, gui, mo, topic, viz):
    _r = gui.run(topic.granularity, bits=bits.value, group_size=group.value)

    def _show(r):
        results = r["results"]
        accepted = r["accepted"]
        configs = list(next(iter(accepted.values())))
        return mo.vstack(
            [
                gui.figure(
                    viz.eco_ao.error_maps(
                        r["weight"],
                        {name: v["error"] for name, v in results.items()},
                        {
                            name: f"{v['scales']} scales · SQNR {v['SQNR dB']:.1f} dB"
                            for name, v in results.items()
                        },
                    )
                ),
                gui.table(
                    [
                        {"variant": name} | {k: v for k, v in res.items() if k != "error"}
                        for name, res in results.items()
                    ]
                ),
                mo.md("**Which config accepts which granularity**"),
                gui.figure(
                    viz.category_matrix(
                        [[accepted[g][c] for c in configs] for g in accepted],
                        row_names=list(accepted),
                        col_names=configs,
                    )
                ),
            ]
        )

    gui.demo(
        topic.granularity,
        _r if not isinstance(_r, dict) else _show(_r),
        note="Row 3 and columns 40-47 are loud. With one scale per tensor their range sets "
        "the step size for everything, so the quiet values lose their precision; per-row and "
        "per-group scales confine the damage. Lower the bits to see the gap widen.",
    )


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.per_layer_choices)
    gui.demo(
        topic.per_layer_choices,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                mo.md("**The rules**"),
                gui.facts(_r["rules"]),
                mo.md("**After `quantize_(model, FqnToConfig(rules), filter_fn=None)`**"),
                gui.table(_r["FqnToConfig result"]),
                mo.md("**After `quantize_(model, config, filter_fn=enc layers only)`**"),
                gui.table(_r["filter_fn result"]),
                gui.facts({k: v for k, v in _r.items() if not isinstance(v, list | dict)}),
            ]
        ),
        note="`dec2.weight: None` wins over the `re:dec\\d` regex because an exact parameter "
        "name ranks first. `enc2` matches no rule and stays float.",
    )


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.kernels_and_packing)
    gui.demo(
        topic.kernels_and_packing,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                gui.table(_r["KernelPreference"]),
                gui.facts(
                    {
                        "PackingFormat members": _r["PackingFormat members"],
                        "PackingFormat.PLAIN": _r["PackingFormat.PLAIN"],
                    }
                ),
                gui.table(_r["int4 packing formats"]),
                gui.table(_r["intx packing formats"]),
                gui.table(_r["float8 kernel preferences"]),
            ]
        ),
        note="Each row is a real attempt on this machine. The messages are torchao's own: "
        "they name the GPU generation or the kernel package a layout is built for.",
    )


@app.cell
def _(gui, mo):
    compile_config = mo.ui.dropdown(
        [
            "Int8WeightOnlyConfig",
            "Int8DynamicActivationInt8WeightConfig",
            "IntxWeightOnlyConfig (int4, group 32)",
            "Float8WeightOnlyConfig",
        ],
        value="Int8DynamicActivationInt8WeightConfig",
        label="config",
    )
    compile_button = gui.run_button("Compile float and quantized")
    mo.hstack([compile_config, compile_button], justify="start", gap=2)
    return compile_button, compile_config


@app.cell
def _(Unavailable, compile_button, compile_config, gui, mo, topic, viz):
    def _compiled():
        r = gui.run(topic.compiled_quantized, config_name=compile_config.value)
        if isinstance(r, Unavailable):
            return r
        return mo.vstack(
            [
                gui.figure(
                    viz.compiler.grouped_bars(
                        {
                            label: {k: v for k, v in t.items() if k.endswith("ms")}
                            for label, t in r["timings"].items()
                        },
                        ylabel="ms per batch of 1024 (median)",
                        title="eager versus torch.compile on this CPU (reported only)",
                    )
                ),
                gui.facts(
                    {
                        "first compiled call, s": {
                            k: round(v["first compiled call s"], 2) for k, v in r["timings"].items()
                        },
                        "compiled equals eager": r["compiled equals eager (atol 1e-3)"],
                        "accuracy, quantized": r["accuracy, quantized"],
                    }
                ),
            ]
        )

    gui.demo(
        topic.compiled_quantized,
        _compiled() if compile_button.value else mo.md("*Press the button to run this demo.*"),
        note="Needs a working C++ compiler for inductor. Timings on a shared machine vary; "
        "compare the bars of one run, not numbers across runs.",
    )


if __name__ == "__main__":
    app.run()
