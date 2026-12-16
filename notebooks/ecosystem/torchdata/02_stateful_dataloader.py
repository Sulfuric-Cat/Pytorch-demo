import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="torchdata/02 · StatefulDataLoader")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchdata import t02_stateful_dataloader as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(viz):
    def strip(result):
        """Uninterrupted order next to the interrupted-and-resumed order, item by item."""
        flat_before = [v for b in result["before the checkpoint"] for v in b]
        flat_after = [v for b in result["after resuming"] for v in b]
        return viz.eco_tensordict.resume_strip(
            {
                "uninterrupted": [v for b in result["uninterrupted"] for v in b],
                "checkpoint + resume": flat_before + flat_after,
            },
            split=len(flat_before),
            title=f"{result['kind']}: items in the order they were returned",
        )

    return (strip,)


@app.cell
def _(mo):
    di_n = mo.ui.slider(1, 30, value=10, label="items", show_value=True)
    di_batch = mo.ui.slider(1, 8, value=4, label="batch_size", show_value=True)
    di_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([di_n, di_batch, di_seed], justify="start", gap=2)
    return di_batch, di_n, di_seed


@app.cell
def _(di_batch, di_n, di_seed, gui, topic):
    gui.demo(
        topic.drop_in,
        gui.facts(
            gui.run(topic.drop_in, n=di_n.value, batch_size=di_batch.value, seed=di_seed.value)
        ),
    )


@app.cell
def _(mo, topic):
    rs_kind = mo.ui.dropdown(list(topic._KINDS), value=topic._KINDS[0], label="source")
    rs_n = mo.ui.slider(2, 40, value=20, label="items", show_value=True)
    rs_batch = mo.ui.slider(1, 8, value=3, label="batch_size", show_value=True)
    rs_stop = mo.ui.slider(0, 10, value=3, label="checkpoint after batch", show_value=True)
    rs_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([rs_kind, rs_n, rs_batch, rs_stop, rs_seed], justify="start", gap=2)
    return rs_batch, rs_kind, rs_n, rs_seed, rs_stop


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    rs_batch,
    rs_kind,
    rs_n,
    rs_seed,
    rs_stop,
    strip,
    topic,
):
    _r = gui.run(
        topic.resume,
        kind=rs_kind.value,
        n=rs_n.value,
        batch_size=rs_batch.value,
        stop_after=rs_stop.value,
        seed=rs_seed.value,
    )
    gui.demo(
        topic.resume,
        gui.facts(_r)
        if isinstance(_r, Unavailable)
        else mo.vstack([gui.figure(strip(_r)), gui.facts(_r)]),
        note="The two rows match item for item: the resumed loader continues exactly.",
    )


@app.cell
def _(gui, mo, topic):
    rw_kind = mo.ui.dropdown(list(topic._KINDS), value=topic._KINDS[0], label="source")
    rw_workers = mo.ui.slider(1, 4, value=2, label="workers", show_value=True)
    rw_stop = mo.ui.slider(0, 6, value=3, label="checkpoint after batch", show_value=True)
    rw_button = gui.run_button("Run three loaders with workers")
    mo.hstack([rw_kind, rw_workers, rw_stop, rw_button], justify="start", gap=2)
    return rw_button, rw_kind, rw_stop, rw_workers


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    rw_button,
    rw_kind,
    rw_stop,
    rw_workers,
    strip,
    topic,
):
    if rw_button.value:
        _w = gui.run(
            topic.resume_with_workers,
            kind=rw_kind.value,
            workers=rw_workers.value,
            stop_after=rw_stop.value,
        )
        _out = (
            gui.facts(_w)
            if isinstance(_w, Unavailable)
            else mo.vstack([gui.figure(strip(_w)), gui.facts(_w)])
        )
    else:
        _out = mo.md("*Starting worker processes takes seconds: press the button.*")
    gui.demo(
        topic.resume_with_workers,
        _out,
        note="Batches alternate between workers; the iterable source shows each worker's stride.",
    )


@app.cell
def _(mo):
    ws_n = mo.ui.slider(4, 40, value=20, label="items", show_value=True)
    ws_batch = mo.ui.slider(1, 8, value=4, label="batch_size", show_value=True)
    ws_stop = mo.ui.slider(0, 5, value=3, label="checkpoint after batch", show_value=True)
    mo.hstack([ws_n, ws_batch, ws_stop], justify="start", gap=2)
    return ws_batch, ws_n, ws_stop


@app.cell
def _(Unavailable, gui, mo, topic, viz, ws_batch, ws_n, ws_stop):
    _s = gui.run(
        topic.without_state, n=ws_n.value, batch_size=ws_batch.value, stop_after=ws_stop.value
    )
    gui.demo(
        topic.without_state,
        gui.facts(_s)
        if isinstance(_s, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        {
                            "stateful stream": _s[
                                "ResumableStream: items produced by the resumed run"
                            ],
                            "stream without state": _s[
                                "PlainStream: items produced by the resumed run"
                            ],
                            "DataLoader, skipping": _s["plain DataLoader, skipping by hand: reads"],
                        },
                        ylabel="items read after the restart",
                    )
                ),
                gui.facts(_s),
            ]
        ),
        note="Re-reads are cheap here; with images or network reads they cost real time.",
    )


if __name__ == "__main__":
    app.run()
