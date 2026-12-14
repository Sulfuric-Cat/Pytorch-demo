import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/13 · Serialization and interop")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t13_serialization as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    save_length = mo.ui.slider(
        1, 5000, step=1, value=1000, label="elements in 'weights'", show_value=True
    )
    save_length
    return (save_length,)


@app.cell
def _(Unavailable, gui, mo, save_length, topic):
    _r = gui.run(topic.save_and_load, length=save_length.value)
    gui.demo(
        topic.save_and_load,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack([gui.table(_r["records"]), gui.facts(_r["facts"])]),
        note=(
            "Every record starts on a 64-byte boundary, so a memory-mapped tensor is "
            "aligned. The folder inside the archive is named after the file."
        ),
    )


@app.cell
def _(mo):
    view_length = mo.ui.slider(1, 500, step=1, value=5, label="length of the view", show_value=True)
    view_length
    return (view_length,)


@app.cell
def _(Unavailable, gui, mo, topic, view_length, viz):
    _r = gui.run(topic.views_and_storage, view_length=view_length.value)
    gui.demo(
        topic.views_and_storage,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        _r["file sizes (bytes)"], ylabel="file size (bytes)", horizontal=True
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        ),
        note=(
            "The small view alone produces a file as big as the whole tensor: the "
            "storage is what gets written. Saving both together costs almost nothing extra."
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.weights_only_table,
        gui.table(gui.run(topic.weights_only_table)),
        note="UnpicklingError rows load with weights_only=False, which can run code from the file.",
    )


@app.cell
def _(mo):
    safe_lr = mo.ui.slider(
        0.001, 1.0, step=0.001, value=0.05, label="lr stored in RunConfig", show_value=True
    )
    safe_lr
    return (safe_lr,)


@app.cell
def _(gui, safe_lr, topic):
    gui.demo(topic.safe_globals_demo, gui.facts(gui.run(topic.safe_globals_demo, lr=safe_lr.value)))


@app.cell
def _(gui, topic):
    gui.demo(topic.module_state, gui.facts(gui.run(topic.module_state)))


@app.cell
def _(mo):
    resume_before = mo.ui.slider(
        5, 100, step=5, value=30, label="steps before the checkpoint", show_value=True
    )
    resume_after = mo.ui.slider(5, 100, step=5, value=30, label="steps after", show_value=True)
    mo.hstack([resume_before, resume_after], justify="start", gap=2)
    return resume_after, resume_before


@app.cell
def _(Unavailable, gui, mo, resume_after, resume_before, topic, viz):
    _r = gui.run(
        topic.checkpoint_resume, steps_before=resume_before.value, steps_after=resume_after.value
    )
    gui.demo(
        topic.checkpoint_resume,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.numerics.curve_panels(
                        {
                            "training loss": {
                                _k: (range(1, len(_v) + 1), _v) for _k, _v in _r["losses"].items()
                            },
                            "loss minus the uninterrupted run": {
                                _k: (
                                    range(1, len(_v) + 1),
                                    [
                                        _a - _b
                                        for _a, _b in zip(
                                            _v, _r["losses"]["uninterrupted"], strict=True
                                        )
                                    ],
                                )
                                for _k, _v in _r["losses"].items()
                            },
                        },
                        columns=2,
                        xlabels={
                            "training loss": "step",
                            "loss minus the uninterrupted run": "step",
                        },
                        panel_width=4.6,
                        legend="first",
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        ),
        note=(
            "The resumed run lies exactly on the uninterrupted one: its difference is 0 "
            "at every step. Without the optimizer state Adam restarts its moment "
            "estimates, and the losses part ways right after the checkpoint."
        ),
    )


@app.cell
def _(mo):
    mmap_size = mo.ui.dropdown(
        {"2 MB": 2, "32 MB": 32, "128 MB": 128}, value="32 MB", label="file size"
    )
    mmap_size
    return (mmap_size,)


@app.cell
def _(gui, mmap_size, topic):
    gui.demo(
        topic.mmap_and_map_location,
        gui.facts(gui.run(topic.mmap_and_map_location, megabytes=mmap_size.value)),
        note="Timings are from a shared machine; the mmap load returns before any data is read.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.serialization_helpers, gui.facts(gui.run(topic.serialization_helpers)))


@app.cell
def _(gui, topic):
    gui.demo(topic.dlpack_exchange, gui.facts(gui.run(topic.dlpack_exchange)))


@app.cell
def _(gui, topic):
    gui.demo(
        topic.numpy_bridge,
        gui.table(gui.run(topic.numpy_bridge)),
        note="Where memory is shared, a write on one side is visible on the other.",
    )


if __name__ == "__main__":
    app.run()
