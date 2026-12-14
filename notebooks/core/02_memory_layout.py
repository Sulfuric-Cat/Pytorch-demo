import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/02 · Storage, views, strides and memory layout",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t02_memory_layout as topic

    return gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    rows = mo.ui.slider(2, 5, value=3, label="rows", show_value=True)
    cols = mo.ui.slider(2, 6, value=4, label="cols", show_value=True)
    mo.hstack([rows, cols], justify="start", gap=2)
    return cols, rows


@app.cell
def _(cols, gui, rows, topic):
    gui.demo(
        topic.storage_and_views,
        gui.table(gui.run(topic.storage_and_views, rows=rows.value, cols=cols.value)),
        note="Eight tensors, one buffer (except the clone). Only the header columns change.",
    )


@app.cell
def _(mo):
    view = mo.ui.dropdown(
        [
            "original",
            "transpose",
            "slice with step",
            "one row",
            "one column",
            "diagonal",
            "expand a column",
        ],
        value="transpose",
        label="view",
    )
    map_rows = mo.ui.slider(2, 5, value=3, label="rows", show_value=True)
    map_cols = mo.ui.slider(2, 6, value=4, label="cols", show_value=True)
    mo.hstack([view, map_rows, map_cols], justify="start", gap=2)
    return map_cols, map_rows, view


@app.cell
def _(gui, map_cols, map_rows, mo, topic, view, viz):
    _r = gui.run(topic.stride_map, rows=map_rows.value, cols=map_cols.value, view=view.value)
    gui.demo(
        topic.stride_map,
        mo.vstack(
            [
                gui.figure(viz.tensors.stride_map(_r)),
                gui.facts(
                    {
                        "shape": _r["shape"],
                        "stride": _r["stride"],
                        "storage_offset": _r["storage_offset"],
                        "is_contiguous": _r["is_contiguous"],
                    }
                ),
            ]
        ),
        note=(
            "Element `[i, j]` reads slot `offset + i * stride[0] + j * stride[1]`. "
            "Pick a view and watch which slots it reads, in which order. Grey slots are skipped."
        ),
    )


@app.cell
def _(cols, gui, rows, topic):
    gui.demo(
        topic.contiguity,
        gui.table(gui.run(topic.contiguity, rows=rows.value, cols=cols.value)),
        note="Uses the rows and cols sliders at the top.",
    )


@app.cell
def _(cols, gui, mo, rows, topic):
    _v = gui.run(topic.view_vs_reshape, rows=rows.value, cols=cols.value)
    gui.demo(
        topic.view_vs_reshape,
        mo.vstack(
            [
                gui.facts({k: v for k, v in _v.items() if k != "base.T.reshape(-1)"}),
                gui.tensor(_v["base.T.reshape(-1)"], "base.T.reshape(-1)"),
            ]
        ),
    )


@app.cell
def _(mo):
    length = mo.ui.slider(4, 16, value=8, label="signal length", show_value=True)
    window = mo.ui.slider(1, 4, value=3, label="window", show_value=True)
    step = mo.ui.slider(1, 3, value=1, label="step", show_value=True)
    mo.hstack([length, window, step], justify="start", gap=2)
    return length, step, window


@app.cell
def _(gui, length, mo, step, topic, viz, window):
    _s = gui.run(topic.sliding_windows, length=length.value, window=window.value, step=step.value)
    _name = "as_strided(signal, (count, window), (step, 1))"
    gui.demo(
        topic.sliding_windows,
        mo.vstack(
            [
                gui.figure(
                    viz.tensors.cell_panels(
                        {
                            "signal": _s["signal"],
                            "windows (a view)": _s[_name],
                            "moving average": _s["moving average from the view"],
                            "zeros after add_(1) through the windows": _s[
                                "zeros(length) after add_(1) through its windows"
                            ],
                        },
                        columns=2,
                    )
                ),
                gui.facts({k: v for k, v in _s.items() if not hasattr(v, "shape")}),
            ]
        ),
        note=(
            "The windows hold more elements than the storage has: they overlap. The last panel "
            "shows why writing through them is unsafe."
        ),
    )


@app.cell
def _(mo):
    times = mo.ui.slider(2, 8, value=4, label="times", show_value=True)
    times
    return (times,)


@app.cell
def _(gui, rows, times, topic):
    gui.demo(
        topic.expand_vs_repeat,
        gui.facts(gui.run(topic.expand_vs_repeat, rows=rows.value, times=times.value)),
        note="The expanded tensor never needs more bytes than the column, whatever `times` is.",
    )


@app.cell
def _(mo):
    channels = mo.ui.slider(1, 4, value=3, label="channels", show_value=True)
    height = mo.ui.slider(1, 3, value=2, label="height", show_value=True)
    width = mo.ui.slider(1, 3, value=2, label="width", show_value=True)
    mo.hstack([channels, height, width], justify="start", gap=2)
    return channels, height, width


@app.cell
def _(channels, gui, height, mo, topic, viz, width):
    _m = gui.run(
        topic.memory_formats, channels=channels.value, height=height.value, width=width.value
    )
    _strips = {
        "contiguous_format (NCHW bytes)": _m["channel of each slot, contiguous_format"],
        "channels_last (NHWC bytes)": _m["channel of each slot, channels_last"],
    }
    gui.demo(
        topic.memory_formats,
        mo.vstack(
            [
                gui.figure(viz.tensors.labeled_strips(_strips, legend="number = channel")),
                gui.facts({k: v for k, v in _m.items() if not k.startswith("channel of")}),
            ]
        ),
        note=(
            "Each strip is the storage of a batch of two images, front to back. Same values, "
            "same shape; `channels_last` interleaves the channels of each pixel."
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.view_ops_table,
        gui.table(gui.run(topic.view_ops_table), page_size=50),
        note="Every op of the Tensor Views page, tested by writing into its result.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.copy_twins, gui.table(gui.run(topic.copy_twins)))


@app.cell
def _(gui, topic):
    gui.demo(topic.clone_detach, gui.facts(gui.run(topic.clone_detach)))


@app.cell
def _(mo):
    count = mo.ui.slider(2, 8, step=2, value=4, label="elements", show_value=True)
    count
    return (count,)


@app.cell
def _(count, gui, topic):
    gui.demo(topic.untyped_storage, gui.facts(gui.run(topic.untyped_storage, count=count.value)))


if __name__ == "__main__":
    app.run()
