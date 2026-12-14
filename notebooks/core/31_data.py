import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/31 · Datasets and DataLoader")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t31_data as topic

    return gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    map_n = mo.ui.slider(1, 20, value=10, label="n", show_value=True)
    map_batch = mo.ui.slider(1, 8, value=4, label="batch_size", show_value=True)
    mo.hstack([map_n, map_batch], justify="start", gap=2)
    return map_batch, map_n


@app.cell
def _(gui, map_batch, map_n, topic):
    gui.demo(
        topic.map_style,
        gui.facts(gui.run(topic.map_style, n=map_n.value, batch_size=map_batch.value)),
    )


@app.cell
def _(mo):
    stream_end = mo.ui.slider(1, 20, value=10, label="items", show_value=True)
    stream_batch = mo.ui.slider(1, 8, value=4, label="batch_size", show_value=True)
    mo.hstack([stream_end, stream_batch], justify="start", gap=2)
    return stream_batch, stream_end


@app.cell
def _(gui, stream_batch, stream_end, topic):
    gui.demo(
        topic.iterable_style,
        gui.facts(
            gui.run(topic.iterable_style, end=stream_end.value, batch_size=stream_batch.value)
        ),
    )


@app.cell
def _(mo):
    tools_seed = mo.ui.number(0, 999, value=0, label="random_split seed")
    tools_seed
    return (tools_seed,)


@app.cell
def _(gui, tools_seed, topic):
    gui.demo(
        topic.dataset_tools,
        gui.facts(gui.run(topic.dataset_tools, seed=tools_seed.value)),
    )


@app.cell
def _(mo):
    batch_n = mo.ui.slider(1, 20, value=10, label="n", show_value=True)
    batch_size = mo.ui.slider(1, 8, value=4, label="batch_size", show_value=True)
    batch_drop = mo.ui.switch(value=False, label="drop_last")
    batch_shuffle = mo.ui.switch(value=False, label="shuffle")
    mo.hstack([batch_n, batch_size, batch_drop, batch_shuffle], justify="start", gap=2)
    return batch_drop, batch_n, batch_shuffle, batch_size


@app.cell
def _(batch_drop, batch_n, batch_shuffle, batch_size, gui, topic):
    gui.demo(
        topic.batching,
        gui.facts(
            gui.run(
                topic.batching,
                n=batch_n.value,
                batch_size=batch_size.value,
                drop_last=batch_drop.value,
                shuffle=batch_shuffle.value,
            )
        ),
        note="The first list shows which sample indices ended up in each batch.",
    )


@app.cell
def _(mo):
    pad_batch = mo.ui.slider(2, 12, value=6, label="batch_size", show_value=True)
    pad_len = mo.ui.slider(2, 20, value=10, label="max length", show_value=True)
    pad_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([pad_batch, pad_len, pad_seed], justify="start", gap=2)
    return pad_batch, pad_len, pad_seed


@app.cell
def _(gui, mo, pad_batch, pad_len, pad_seed, topic, viz):
    _p = gui.run(
        topic.padding_collate,
        batch_size=pad_batch.value,
        max_len=pad_len.value,
        seed=pad_seed.value,
    )
    gui.demo(
        topic.padding_collate,
        mo.vstack(
            [
                gui.figure(viz.tensor_heatmap(_p["padded tokens"])),
                gui.facts({k: v for k, v in _p.items() if k not in ("padded tokens", "mask")}),
            ]
        ),
        note="One row per sequence; the zeros on the right of each row are padding.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.collate_registry, gui.facts(gui.run(topic.collate_registry)))


@app.cell
def _(mo):
    sampler_n = mo.ui.slider(2, 20, value=10, label="n", show_value=True)
    sampler_batch = mo.ui.slider(1, 8, value=4, label="batch_size", show_value=True)
    sampler_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([sampler_n, sampler_batch, sampler_seed], justify="start", gap=2)
    return sampler_batch, sampler_n, sampler_seed


@app.cell
def _(gui, sampler_batch, sampler_n, sampler_seed, topic):
    gui.demo(
        topic.samplers,
        gui.facts(
            gui.run(
                topic.samplers,
                n=sampler_n.value,
                batch_size=sampler_batch.value,
                seed=sampler_seed.value,
            )
        ),
    )


@app.cell
def _(mo):
    bucket_batch = mo.ui.slider(2, 32, value=8, label="batch_size", show_value=True)
    bucket_pool = mo.ui.slider(1, 16, value=4, label="batches per sorting pool", show_value=True)
    mo.hstack([bucket_batch, bucket_pool], justify="start", gap=2)
    return bucket_batch, bucket_pool


@app.cell
def _(bucket_batch, bucket_pool, gui, mo, topic, viz):
    _b = gui.run(topic.bucket_sampler, batch_size=bucket_batch.value, pool=bucket_pool.value)
    gui.demo(
        topic.bucket_sampler,
        mo.vstack(
            [
                gui.figure(
                    viz.training.padding_picture(
                        {
                            "shuffled": _b["lengths in the first 4 shuffled batches"],
                            "bucketed": _b["lengths in the first 4 bucketed batches"],
                        }
                    )
                ),
                gui.facts(
                    {k: v for k, v in _b.items() if not k.startswith("lengths in the first")}
                ),
            ]
        ),
        note=(
            "The first four batches of each strategy; gray is padding the model computes on "
            "for nothing. A pool of 1 batch sorts nothing across batches: no gain."
        ),
    )


@app.cell
def _(mo):
    weight_common = mo.ui.slider(100, 2000, step=100, value=900, label="class 0", show_value=True)
    weight_mid = mo.ui.slider(10, 500, step=10, value=90, label="class 1", show_value=True)
    weight_rare = mo.ui.slider(1, 100, value=10, label="class 2", show_value=True)
    mo.hstack([weight_common, weight_mid, weight_rare], justify="start", gap=2)
    return weight_common, weight_mid, weight_rare


@app.cell
def _(gui, mo, topic, viz, weight_common, weight_mid, weight_rare):
    _w = gui.run(
        topic.weighted_sampler,
        counts=(weight_common.value, weight_mid.value, weight_rare.value),
    )
    gui.demo(
        topic.weighted_sampler,
        mo.vstack(
            [
                gui.figure(
                    viz.training.grouped_bars(
                        {
                            k: _w[k]
                            for k in (
                                "in the dataset",
                                "drawn by RandomSampler",
                                "drawn by WeightedRandomSampler",
                            )
                        },
                        _w["classes"],
                        ylabel="samples",
                    )
                ),
                gui.facts({k: v for k, v in _w.items() if k != "classes"}),
            ]
        ),
        note="1000 draws each. The weighted sampler draws every class about equally often.",
    )


@app.cell
def _(mo):
    dist_n = mo.ui.slider(1, 20, value=10, label="dataset size", show_value=True)
    dist_ranks = mo.ui.slider(1, 4, value=3, label="num_replicas", show_value=True)
    dist_epoch = mo.ui.slider(0, 5, value=0, label="set_epoch", show_value=True)
    dist_shuffle = mo.ui.switch(value=True, label="shuffle")
    mo.hstack([dist_n, dist_ranks, dist_epoch, dist_shuffle], justify="start", gap=2)
    return dist_epoch, dist_n, dist_ranks, dist_shuffle


@app.cell
def _(dist_epoch, dist_n, dist_ranks, dist_shuffle, gui, topic):
    gui.demo(
        topic.distributed_sampler,
        gui.facts(
            gui.run(
                topic.distributed_sampler,
                n=dist_n.value,
                num_replicas=dist_ranks.value,
                epoch=dist_epoch.value,
                shuffle=dist_shuffle.value,
            )
        ),
    )


@app.cell
def _(mo):
    workers_n = mo.ui.slider(0, 2, value=2, label="num_workers", show_value=True)
    workers_shard = mo.ui.switch(value=False, label="shard by worker id")
    # spawn starts a fresh interpreter per worker, as Windows and macOS do:
    # a few seconds per run, but it proves the classes pickle.
    workers_context = mo.ui.dropdown(
        ["default", "spawn"], value="default", label="multiprocessing_context"
    )
    mo.hstack([workers_n, workers_shard, workers_context], justify="start", gap=2)
    return workers_context, workers_n, workers_shard


@app.cell
def _(gui, mo, topic, viz, workers_context, workers_n, workers_shard):
    _i = gui.run(
        topic.iterable_workers,
        num_workers=workers_n.value,
        shard=workers_shard.value,
        context=workers_context.value,
    )
    gui.demo(
        topic.iterable_workers,
        mo.vstack(
            [
                gui.figure(
                    viz.training.arrival_plot(
                        _i["values in arrival order"], _i["worker of each value"]
                    )
                ),
                gui.facts(
                    {
                        k: v
                        for k, v in _i.items()
                        if k not in ("values in arrival order", "worker of each value")
                    }
                ),
            ]
        ),
        note=(
            "With two workers and no sharding every value arrives twice, once from each "
            "worker. Switch sharding on: each value once, the workers taking turns."
        ),
    )


@app.cell
def _(mo):
    seed_workers = mo.ui.slider(1, 2, value=2, label="num_workers", show_value=True)
    seed_value = mo.ui.number(0, 999, value=0, label="generator seed")
    seed_context = mo.ui.dropdown(
        ["default", "spawn"], value="default", label="multiprocessing_context"
    )
    mo.hstack([seed_workers, seed_value, seed_context], justify="start", gap=2)
    return seed_context, seed_value, seed_workers


@app.cell
def _(gui, mo, seed_context, seed_value, seed_workers, topic):
    _s = gui.run(
        topic.worker_seeding,
        num_workers=seed_workers.value,
        seed=seed_value.value,
        context=seed_context.value,
    )
    gui.demo(
        topic.worker_seeding,
        mo.vstack([gui.table(_s["rows"]), gui.facts({k: v for k, v in _s.items() if k != "rows"})]),
        note="Each row is one sample: the worker that loaded it and the numbers its generators gave.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.worker_lifecycle,
        gui.facts(gui.run(topic.worker_lifecycle)),
        note="Sample 0 is 20 times slower than the others; watch where it arrives.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.worker_timeout, gui.facts(gui.run(topic.worker_timeout)))


@app.cell
def _(mo):
    pin_mb = mo.ui.slider(1, 256, value=16, label="megabytes", show_value=True)
    pin_mb
    return (pin_mb,)


@app.cell
def _(gui, pin_mb, topic):
    gui.demo(
        topic.pinned_memory,
        gui.facts(gui.run(topic.pinned_memory, megabytes=pin_mb.value)),
        note=(
            "With an accelerator: a non_blocking copy from pinned memory returns before the "
            "copy is done; from pageable memory it cannot."
        ),
    )


@app.cell
def _(gui, mo):
    tp_items = mo.ui.slider(32, 512, step=32, value=128, label="samples", show_value=True)
    tp_delay = mo.ui.dropdown(
        {"1 ms": 0.001, "5 ms": 0.005, "20 ms": 0.02}, value="5 ms", label="time per sample"
    )
    tp_workers = mo.ui.slider(1, 4, value=2, label="up to num_workers", show_value=True)
    tp_button = gui.run_button("Measure")
    mo.hstack([tp_items, tp_delay, tp_workers, tp_button], justify="start", gap=2)
    return tp_button, tp_delay, tp_items, tp_workers


@app.cell
def _(gui, mo, topic, tp_button, tp_delay, tp_items, tp_workers, viz):
    if tp_button.value:
        _t = gui.run(
            topic.throughput,
            items=tp_items.value,
            delay=tp_delay.value,
            max_workers=tp_workers.value,
        )
        _out = mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        {
                            f"{r['num_workers']} workers": r["batches per second"]
                            for r in _t["rows"]
                        },
                        ylabel="batches per second",
                    )
                ),
                gui.table(_t["rows"]),
            ]
        )
    else:
        _out = mo.md("*Press **Measure** to run this demo.*")
    gui.demo(
        topic.throughput,
        _out,
        note="One measurement on a shared machine: reported, not promised.",
    )


if __name__ == "__main__":
    app.run()
