import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/37 · AOTInductor")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t37_aotinductor as topic
    from torch_tour.env import Unavailable

    def shown(result, render):
        """Render a result, or pass an Unavailable on for gui.demo to explain."""
        return result if isinstance(result, Unavailable) else render(result)

    return Unavailable, gui, mo, shown, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo):
    hidden = mo.ui.slider(8, 256, step=8, value=16, label="hidden units", show_value=True)
    batch = mo.ui.slider(1, 64, value=3, label="example batch", show_value=True)
    compile_button = gui.run_button("Compile and package (several seconds)")
    mo.hstack([hidden, batch, compile_button], justify="start", gap=2)
    return batch, compile_button, hidden


@app.cell
def _(Unavailable, batch, compile_button, gui, hidden, mo, topic):
    def _compile():
        r = gui.run(topic.compile_and_load, hidden=hidden.value, batch=batch.value)
        if isinstance(r, Unavailable):
            return r
        return mo.vstack(
            [
                gui.facts({k: v for k, v in r.items() if k != "package entries"}),
                mo.md("**Inside the .pt2 (a zip file)**"),
                gui.table(r["package entries"]),
            ]
        )

    gui.demo(
        topic.compile_and_load,
        _compile() if compile_button.value else mo.md("*Press the button to run this demo.*"),
        note="Compiling takes seconds, loading milliseconds: the C++ compiler ran once, "
        "ahead of time. The shared library is almost the whole package; the .cpp files are "
        "the generated source, kept so you can read what was compiled.",
    )


@app.cell
def _(gui, mo):
    low = mo.ui.slider(1, 8, value=1, label="Dim min", show_value=True)
    high = mo.ui.slider(16, 128, step=16, value=64, label="Dim max", show_value=True)
    fresh_button = gui.run_button("Run the package in a new process")
    mo.hstack([low, high, fresh_button], justify="start", gap=2)
    return fresh_button, high, low


@app.cell
def _(Unavailable, fresh_button, gui, high, low, mo, topic):
    def _fresh():
        r = gui.run(topic.fresh_process, low=low.value, high=high.value)
        if isinstance(r, Unavailable):
            return r
        return mo.vstack(
            [
                gui.table(r["runs in the child process"]),
                gui.facts({k: v for k, v in r.items() if k != "runs in the child process"}),
            ]
        )

    gui.demo(
        topic.fresh_process,
        _fresh() if fresh_button.value else mo.md("*Press the button to run this demo.*"),
        note="The child imports only torch. Without checks the compiled code ran every size "
        "tried here, also outside the declared range. With the check it enforces the range, "
        "and its lower bound is 2 even for `min=1`: the compiler treats sizes 0 and 1 as "
        "special cases (the inductor option `aot_inductor.check_lowerbound=False` drops this "
        "lower-bound check).",
    )


@app.cell
def _(gui, mo):
    keep_constants = mo.ui.switch(value=True, label="always_keep_tensor_constants")
    swap_button = gui.run_button("Compile and swap weights")
    mo.hstack([keep_constants, swap_button], justify="start", gap=2)
    return keep_constants, swap_button


@app.cell
def _(gui, keep_constants, mo, shown, swap_button, topic):
    gui.demo(
        topic.swap_weights,
        shown(gui.run(topic.swap_weights, keep_constants=keep_constants.value), gui.facts)
        if swap_button.value
        else mo.md("*Press the button to run this demo.*"),
        note="Switch the option off: the 4-element bias of the last layer is compiled into the "
        "code as literal numbers, so `get_constant_fqns()` no longer lists it and "
        "`load_constants` refuses the full state_dict.",
    )


@app.cell
def _(gui, mo):
    lat_hidden = mo.ui.dropdown({"64": 64, "256": 256, "1024": 1024}, value="256", label="hidden")
    batches = mo.ui.text(value="1,32,256", label="batch sizes")
    freezing = mo.ui.switch(value=False, label="freezing")
    latency_button = gui.run_button("Time eager, AOT and torch.compile")
    mo.hstack([lat_hidden, batches, freezing, latency_button], justify="start", gap=2)
    return batches, freezing, lat_hidden, latency_button


@app.cell
def _(
    Unavailable,
    batches,
    freezing,
    gui,
    lat_hidden,
    latency_button,
    mo,
    topic,
    viz,
):
    def _latency():
        r = gui.run(
            topic.latency, hidden=lat_hidden.value, batches=batches.value, freezing=freezing.value
        )
        if isinstance(r, Unavailable):
            return r
        return mo.vstack(
            [
                gui.figure(
                    viz.compiler.grouped_bars(
                        r["milliseconds per call (best of repeats)"],
                        ylabel="milliseconds per call",
                        title="best of repeated calls (lower is faster)",
                        logy=False,
                    )
                ),
                gui.facts({k: v for k, v in r.items() if not k.startswith("milliseconds")}),
            ]
        )

    gui.demo(
        topic.latency,
        _latency() if latency_button.value else mo.md("*Press the button to run this demo.*"),
        note="Timings on a shared machine are noisy; compare orders of magnitude, not digits. "
        "For a model this small, Python and dispatch overhead dominate every column.",
    )


@app.cell
def _(gui, shown, topic):
    gui.demo(topic.where_it_fits, shown(gui.run(topic.where_it_fits), gui.table))


if __name__ == "__main__":
    app.run()
