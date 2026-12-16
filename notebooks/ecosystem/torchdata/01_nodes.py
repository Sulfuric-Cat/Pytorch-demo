import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="torchdata/01 · torchdata.nodes")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchdata import t01_nodes as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    fp_n = mo.ui.slider(1, 30, value=10, label="items", show_value=True)
    fp_batch = mo.ui.slider(1, 8, value=3, label="batch_size", show_value=True)
    fp_drop = mo.ui.switch(value=False, label="drop_last")
    mo.hstack([fp_n, fp_batch, fp_drop], justify="start", gap=2)
    return fp_batch, fp_drop, fp_n


@app.cell
def _(Unavailable, fp_batch, fp_drop, fp_n, gui, mo, topic, viz):
    _p = gui.run(
        topic.first_pipeline, n=fp_n.value, batch_size=fp_batch.value, drop_last=fp_drop.value
    )
    gui.demo(
        topic.first_pipeline,
        _p
        if isinstance(_p, Unavailable)
        else mo.vstack(
            [
                mo.mermaid(viz.eco_tensordict.pipeline_mermaid(_p["stages"])),
                gui.facts({k: v for k, v in _p.items() if k != "stages"}),
            ]
        ),
        note="Batcher's drop_last defaults to True; switch it off to keep the short last batch.",
    )


@app.cell
def _(mo):
    ms_n = mo.ui.slider(2, 12, value=6, label="items", show_value=True)
    ms_seed = mo.ui.number(0, 999, value=0, label="seed")
    ms_epochs = mo.ui.slider(1, 4, value=2, label="epochs", show_value=True)
    mo.hstack([ms_n, ms_seed, ms_epochs], justify="start", gap=2)
    return ms_epochs, ms_n, ms_seed


@app.cell
def _(gui, ms_epochs, ms_n, ms_seed, topic):
    gui.demo(
        topic.map_style_sources,
        gui.facts(
            gui.run(
                topic.map_style_sources, n=ms_n.value, seed=ms_seed.value, epochs=ms_epochs.value
            )
        ),
    )


@app.cell
def _(mo):
    cn_n = mo.ui.slider(1, 50, value=20, label="items", show_value=True)
    cn_div = mo.ui.slider(1, 7, value=3, label="keep multiples of", show_value=True)
    mo.hstack([cn_n, cn_div], justify="start", gap=2)
    return cn_div, cn_n


@app.cell
def _(cn_div, cn_n, gui, topic):
    gui.demo(
        topic.custom_node,
        gui.facts(gui.run(topic.custom_node, n=cn_n.value, divisor=cn_div.value)),
    )


@app.cell
def _(mo):
    th_workers = mo.ui.slider(0, 8, value=4, label="threads", show_value=True)
    th_items = mo.ui.slider(4, 32, value=16, label="items", show_value=True)
    th_order = mo.ui.switch(value=True, label="in_order")
    mo.hstack([th_workers, th_items, th_order], justify="start", gap=2)
    return th_items, th_order, th_workers


@app.cell
def _(Unavailable, gui, mo, th_items, th_order, th_workers, topic, viz):
    _t = gui.run(
        topic.parallel_threads,
        workers=th_workers.value,
        items=th_items.value,
        in_order=th_order.value,
    )
    gui.demo(
        topic.parallel_threads,
        _t
        if isinstance(_t, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_tensordict.worker_timeline(
                        _t["events"], title="each bar is one item; every fourth item is slower"
                    )
                ),
                gui.facts({k: v for k, v in _t.items() if k != "events"}),
            ]
        ),
        note="With in_order off, fast items overtake the slow ones in the received order.",
    )


@app.cell
def _(gui, mo):
    pr_workers = mo.ui.slider(1, 4, value=2, label="processes", show_value=True)
    pr_items = mo.ui.slider(2, 16, value=8, label="items", show_value=True)
    pr_button = gui.run_button("Start the processes")
    mo.hstack([pr_workers, pr_items, pr_button], justify="start", gap=2)
    return pr_button, pr_items, pr_workers


@app.cell
def _(Unavailable, gui, mo, pr_button, pr_items, pr_workers, topic, viz):
    if pr_button.value:
        _r = gui.run(topic.parallel_processes, workers=pr_workers.value, items=pr_items.value)
        _out = (
            gui.facts(_r)
            if isinstance(_r, Unavailable)
            else mo.vstack(
                [
                    gui.figure(viz.eco_tensordict.worker_timeline(_r["events"])),
                    gui.facts({k: v for k, v in _r.items() if k != "events"}),
                ]
            )
        )
    else:
        _out = mo.md("*Each worker process takes seconds to start: press the button.*")
    gui.demo(
        topic.parallel_processes,
        _out,
        note="The empty stretch before the first bar is process start-up.",
    )


@app.cell
def _(mo):
    pf_items = mo.ui.slider(1, 20, value=6, label="items", show_value=True)
    pf_factor = mo.ui.slider(1, 8, value=2, label="prefetch_factor", show_value=True)
    mo.hstack([pf_items, pf_factor], justify="start", gap=2)
    return pf_factor, pf_items


@app.cell
def _(gui, pf_factor, pf_items, topic):
    gui.demo(
        topic.prefetch_and_pin,
        gui.facts(
            gui.run(topic.prefetch_and_pin, items=pf_items.value, prefetch_factor=pf_factor.value)
        ),
    )


@app.cell
def _(mo):
    mix_a = mo.ui.slider(0.0, 1.0, step=0.05, value=0.5, label="weight a", show_value=True)
    mix_b = mo.ui.slider(0.0, 1.0, step=0.05, value=0.2, label="weight b", show_value=True)
    mix_c = mo.ui.slider(0.0, 1.0, step=0.05, value=0.3, label="weight c", show_value=True)
    mix_stop = mo.ui.dropdown(
        [
            "CYCLE_UNTIL_ALL_DATASETS_EXHAUSTED",
            "ALL_DATASETS_EXHAUSTED",
            "FIRST_DATASET_EXHAUSTED",
            "CYCLE_FOREVER",
        ],
        value="CYCLE_UNTIL_ALL_DATASETS_EXHAUSTED",
        label="stop_criteria",
    )
    mix_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([mix_a, mix_b, mix_c, mix_stop, mix_seed], justify="start", gap=2)
    return mix_a, mix_b, mix_c, mix_seed, mix_stop


@app.cell
def _(
    Unavailable,
    gui,
    mix_a,
    mix_b,
    mix_c,
    mix_seed,
    mix_stop,
    mo,
    topic,
    viz,
):
    _w = (
        gui.run(
            topic.weighted_mixing,
            weight_a=mix_a.value,
            weight_b=mix_b.value,
            weight_c=mix_c.value,
            stop=mix_stop.value,
            seed=mix_seed.value,
        )
        if mix_a.value + mix_b.value + mix_c.value > 0
        else Unavailable("At least one weight must be positive.")
    )
    gui.demo(
        topic.weighted_mixing,
        _w
        if isinstance(_w, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_tensordict.mixture_bars(
                        _w["observed share"], _w["weight share"], title=_w["stop criteria"]
                    )
                ),
                gui.facts({k: v for k, v in _w.items() if "share" not in k}),
            ]
        ),
        note=(
            "Sources a, b, c hold 100, 20 and 50 items. When a small source is restarted or "
            "the others run out, the observed shares drift from the weights."
        ),
    )


@app.cell
def _(mo):
    ck_n = mo.ui.slider(4, 48, step=4, value=24, label="items", show_value=True)
    ck_batch = mo.ui.slider(1, 8, value=4, label="batch_size", show_value=True)
    ck_stop = mo.ui.slider(0, 12, value=3, label="checkpoint after batch", show_value=True)
    ck_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([ck_n, ck_batch, ck_stop, ck_seed], justify="start", gap=2)
    return ck_batch, ck_n, ck_seed, ck_stop


@app.cell
def _(Unavailable, ck_batch, ck_n, ck_seed, ck_stop, gui, mo, topic, viz):
    _c = gui.run(
        topic.checkpoint_resume,
        n=ck_n.value,
        batch_size=ck_batch.value,
        stop_after=ck_stop.value,
        seed=ck_seed.value,
    )
    if isinstance(_c, Unavailable):
        _out = gui.facts(_c)
    else:
        # Items are squares of the sampled indices; show the indices.
        def _ids(batches):
            return [round(v**0.5) for b in batches for v in b]

        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_tensordict.resume_strip(
                        {
                            "uninterrupted": _ids(_c["uninterrupted run"]),
                            "checkpoint + resume": _ids(_c["before the checkpoint"])
                            + _ids(_c["after resuming"]),
                        },
                        split=len(_ids(_c["before the checkpoint"])),
                        title="sample indices in the order they were produced",
                    )
                ),
                gui.facts(_c),
            ]
        )
    gui.demo(topic.checkpoint_resume, _out)


@app.cell
def _(mo):
    mig_n = mo.ui.slider(1, 32, value=12, label="items", show_value=True)
    mig_batch = mo.ui.slider(1, 8, value=4, label="batch_size", show_value=True)
    mig_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([mig_n, mig_batch, mig_seed], justify="start", gap=2)
    return mig_batch, mig_n, mig_seed


@app.cell
def _(Unavailable, gui, mig_batch, mig_n, mig_seed, mo, topic, viz):
    _m = gui.run(topic.migration, n=mig_n.value, batch_size=mig_batch.value, seed=mig_seed.value)
    gui.demo(
        topic.migration,
        _m
        if isinstance(_m, Unavailable)
        else mo.vstack(
            [
                mo.mermaid(viz.eco_tensordict.pipeline_mermaid(_m["nodes stages"])),
                gui.facts({k: v for k, v in _m.items() if k != "nodes stages"}),
            ]
        ),
    )


@app.cell
def _(gui, mo):
    tp_items = mo.ui.slider(16, 256, step=16, value=64, label="items", show_value=True)
    tp_delay = mo.ui.dropdown(["0.001", "0.005", "0.01", "0.02"], value="0.01", label="delay (s)")
    tp_workers = mo.ui.slider(1, 8, value=4, label="max workers", show_value=True)
    tp_button = gui.run_button("Measure")
    mo.hstack([tp_items, tp_delay, tp_workers, tp_button], justify="start", gap=2)
    return tp_button, tp_delay, tp_items, tp_workers


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    topic,
    tp_button,
    tp_delay,
    tp_items,
    tp_workers,
    viz,
):
    if tp_button.value:
        _t = gui.run(
            topic.throughput,
            items=tp_items.value,
            delay=float(tp_delay.value),
            max_workers=tp_workers.value,
        )
        _out = (
            gui.facts(_t)
            if isinstance(_t, Unavailable)
            else mo.vstack(
                [
                    gui.figure(
                        viz.line_chart(
                            {
                                k: [r[k] for r in _t["rows"]]
                                for k in _t["rows"][0]
                                if k != "workers"
                            },
                            x=[r["workers"] for r in _t["rows"]],
                            xlabel="workers",
                            ylabel="items per second",
                        )
                    ),
                    gui.table(_t["rows"]),
                ]
            )
        )
    else:
        _out = mo.md("*Starting DataLoader worker processes takes seconds: press the button.*")
    gui.demo(topic.throughput, _out)


if __name__ == "__main__":
    app.run()
