import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="executorch/02 · Backends and delegation",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.executorch import t02_backends as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo):
    channels = mo.ui.slider(2, 32, value=8, label="conv channels", show_value=True)
    cumsum = mo.ui.switch(value=True, label="end with cumsum")
    partition_button = gui.run_button("Lower to XNNPACK")
    mo.hstack([channels, cumsum, partition_button], justify="start", gap=2)
    return channels, cumsum, partition_button


@app.cell
def _(Unavailable, channels, cumsum, gui, mo, partition_button, topic, viz):
    def _partition():
        r = gui.run(topic.partition, channels=channels.value, with_cumsum=cumsum.value)
        if isinstance(r, Unavailable):
            return r
        return mo.vstack(
            [
                mo.mermaid(viz.eco_ao.delegation_mermaid(r["rows"], r["delegates"])),
                gui.facts(r["facts"]),
                gui.table([{"module": k} | v for k, v in r["delegates"].items()]),
            ]
        )

    gui.demo(
        topic.partition,
        _partition() if partition_button.value else mo.md("*Press the button to run this demo.*"),
        note="Orange boxes run inside XNNPACK; plain boxes run on the portable kernels. "
        "`linear` reaches XNNPACK whole because to_edge_transform_and_lower lets the "
        "partitioner claim it before decomposition. The first lowering in a process takes "
        "a few seconds while XNNPACK's passes load.",
    )


@app.cell
def _(gui):
    paths_button = gui.run_button("Lower three ways")
    paths_button
    return (paths_button,)


@app.cell
def _(gui, mo, paths_button, topic):
    gui.demo(
        topic.to_backend_paths,
        gui.facts(gui.run(topic.to_backend_paths))
        if paths_button.value
        else mo.md("*Press the button to run this demo.*"),
    )


@app.cell
def _(gui, mo):
    lat_channels = mo.ui.slider(4, 64, step=4, value=16, label="channels", show_value=True)
    lat_size = mo.ui.slider(8, 64, step=8, value=32, label="image size", show_value=True)
    lat_button = gui.run_button("Time eager, portable and XNNPACK")
    mo.hstack([lat_channels, lat_size, lat_button], justify="start", gap=2)
    return lat_button, lat_channels, lat_size


@app.cell
def _(Unavailable, gui, lat_button, lat_channels, lat_size, mo, topic, viz):
    def _latency():
        rows = gui.run(
            topic.portable_vs_delegated, channels=lat_channels.value, size=lat_size.value
        )
        if isinstance(rows, Unavailable):
            return rows
        return mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        {r["variant"]: r["median ms"] for r in rows},
                        ylabel="median ms per call (reported only)",
                    )
                ),
                gui.table(rows),
            ]
        )

    gui.demo(
        topic.portable_vs_delegated,
        _latency() if lat_button.value else mo.md("*Press the button to run this demo.*"),
        note="The portable kernels are written for portability, not speed; XNNPACK's are "
        "tuned per CPU. The XNNPACK file is a little larger: it adds the serialized XNNPACK "
        "graphs (the delegate blobs).",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.other_backends, gui.table(gui.run(topic.other_backends)))


if __name__ == "__main__":
    app.run()
