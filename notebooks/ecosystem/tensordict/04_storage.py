import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="tensordict/04 · Memory-mapped storage and import/export",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.tensordict import t04_storage as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    mmt_n = mo.ui.slider(1, 32, value=6, label="elements", show_value=True)
    mmt_value = mo.ui.number(-100, 100, value=42, label="value written through mapping 1")
    mo.hstack([mmt_n, mmt_value], justify="start", gap=2)
    return mmt_n, mmt_value


@app.cell
def _(gui, mmt_n, mmt_value, topic):
    gui.demo(
        topic.memory_mapped_tensor,
        gui.facts(gui.run(topic.memory_mapped_tensor, n=mmt_n.value, value=float(mmt_value.value))),
    )


@app.cell
def _(mo):
    dir_rows = mo.ui.slider(1, 10_000, value=100, label="rows", show_value=True)
    dir_features = mo.ui.slider(1, 64, value=8, label="obs features", show_value=True)
    mo.hstack([dir_rows, dir_features], justify="start", gap=2)
    return dir_features, dir_rows


@app.cell
def _(Unavailable, dir_features, dir_rows, gui, mo, topic, viz):
    _d = gui.run(topic.memmap_directory, rows=dir_rows.value, features=dir_features.value)
    gui.demo(
        topic.memmap_directory,
        _d
        if isinstance(_d, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.eco_tensordict.file_sizes(_d["files"], title="one file per leaf")),
                mo.md(f"```\n{_d['print_directory_tree']}\n```"),
                gui.facts(
                    {k: v for k, v in _d.items() if k not in ("files", "print_directory_tree")}
                ),
            ]
        ),
        note="The meta.json files hold dtypes, shapes, batch sizes and non-tensor values.",
    )


@app.cell
def _(mo):
    map_mode = mo.ui.dropdown(["r", "r+"], value="r", label="mode")
    map_mode
    return (map_mode,)


@app.cell
def _(gui, map_mode, topic):
    gui.demo(topic.mapping_modes, gui.facts(gui.run(topic.mapping_modes, mode=map_mode.value)))


@app.cell
def _(mo):
    app_chunks = mo.ui.slider(1, 10, value=3, label="chunks", show_value=True)
    app_rows = mo.ui.slider(1, 100, value=10, label="rows per chunk", show_value=True)
    mo.hstack([app_chunks, app_rows], justify="start", gap=2)
    return app_chunks, app_rows


@app.cell
def _(app_chunks, app_rows, gui, topic):
    gui.demo(
        topic.appending,
        gui.facts(gui.run(topic.appending, chunks=app_chunks.value, rows=app_rows.value)),
    )


@app.cell
def _(mo):
    arch_rows = mo.ui.slider(1, 1000, value=100, label="rows", show_value=True)
    arch_rows
    return (arch_rows,)


@app.cell
def _(arch_rows, gui, topic):
    gui.demo(
        topic.archives,
        gui.facts(gui.run(topic.archives, rows=arch_rows.value)),
        note=(
            "zipfile.testzip() names the first entry whose checksum is wrong, or None when "
            "all are right."
        ),
    )


@app.cell
def _(mo):
    cons_leaves = mo.ui.slider(1, 1000, value=200, label="leaves", show_value=True)
    cons_rows = mo.ui.slider(1, 1024, value=64, label="rows", show_value=True)
    mo.hstack([cons_leaves, cons_rows], justify="start", gap=2)
    return cons_leaves, cons_rows


@app.cell
def _(Unavailable, cons_leaves, cons_rows, gui, mo, topic, viz):
    _c = gui.run(topic.consolidation, leaves=cons_leaves.value, rows=cons_rows.value)
    gui.demo(
        topic.consolidation,
        _c
        if isinstance(_c, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        _c["pickle milliseconds"], ylabel="ms per pickle.dumps", logy=True
                    )
                ),
                gui.facts(_c),
            ]
        ),
        note="Timings on a shared machine are noisy; the gap grows with the number of leaves.",
    )


@app.cell
def _(mo):
    table_rows = mo.ui.slider(1, 20, value=4, label="rows", show_value=True)
    table_rows
    return (table_rows,)


@app.cell
def _(gui, table_rows, topic):
    gui.demo(topic.tables, gui.facts(gui.run(topic.tables, rows=table_rows.value)))


@app.cell
def _(gui, topic):
    gui.demo(topic.other_backends, gui.facts(gui.run(topic.other_backends)))


if __name__ == "__main__":
    app.run()
