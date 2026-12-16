import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="torchrec/02 · Embedding modules")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchrec import t02_embeddings as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    eb_pooling = mo.ui.dropdown(["SUM", "MEAN"], value="SUM", label="pooling")
    eb_share = mo.ui.switch(value=True, label="item and history share a table")
    eb_dim = mo.ui.slider(1, 8, value=4, label="embedding_dim", show_value=True)
    mo.hstack([eb_pooling, eb_share, eb_dim], justify="start", gap=2)
    return eb_dim, eb_pooling, eb_share


@app.cell
def _(Unavailable, eb_dim, eb_pooling, eb_share, gui, mo, topic, viz):
    _r = gui.run(
        topic.embedding_bag_collection,
        pooling=eb_pooling.value,
        share_item_table=eb_share.value,
        dim=eb_dim.value,
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.table(_r["configs"]),
                gui.figure(
                    viz.eco_rec.keyed_tensor_layout(
                        _r["values"], _r["keys"], _r["length_per_key"], title="output KeyedTensor"
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.embedding_bag_collection,
        _out,
        note="Input: user [1], [2], [3]; item [5], [7], [6]; history [4, 9, 8], [], [7, 2]. Each feature comes out as one pooled vector per sample, and sample 1's empty history pools to zeros. Turn sharing off and the parameter count grows by one table.",
    )


@app.cell
def _(mo):
    ec_dim = mo.ui.slider(1, 6, value=3, label="embedding_dim", show_value=True)
    ec_dim
    return (ec_dim,)


@app.cell
def _(Unavailable, ec_dim, gui, mo, topic):
    _r = gui.run(topic.embedding_collection, dim=ec_dim.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.tensor(_r["history values"], "out['history'].values(), one row per id"),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.embedding_collection,
        _out,
        note="The history feature has 5 ids in 3 bags (3, 0, 2), so it returns 5 vectors and keeps the lengths; nothing is pooled.",
    )


@app.cell
def _(mo):
    wf_decay = mo.ui.slider(
        0.0, 1.0, step=0.05, value=0.5, label="initial decay per position", show_value=True
    )
    wf_decay
    return (wf_decay,)


@app.cell
def _(gui, topic, wf_decay):
    gui.demo(
        topic.weighted_features,
        gui.facts(gui.run(topic.weighted_features, decay=wf_decay.value)),
        note="The first bag is [4, 9, 8]; its pooled vector weights the newest-first positions by 1, d, d². The position weights are ordinary parameters, so training adjusts how much older history counts.",
    )


@app.cell
def _(mo):
    mc_policy = mo.ui.dropdown(["LFU", "LRU", "DistanceLFU"], value="LFU", label="eviction policy")
    mc_slots = mo.ui.slider(4, 16, value=8, label="table rows", show_value=True)
    mc_batches = mo.ui.slider(5, 40, value=20, label="batches", show_value=True)
    mc_seed = mo.ui.number(0, 99, value=0, label="seed")
    mo.hstack([mc_policy, mc_slots, mc_batches, mc_seed], justify="start", gap=2)
    return mc_batches, mc_policy, mc_seed, mc_slots


@app.cell
def _(
    Unavailable,
    gui,
    mc_batches,
    mc_policy,
    mc_seed,
    mc_slots,
    mo,
    topic,
    viz,
):
    _r = gui.run(
        topic.managed_collisions,
        policy=mc_policy.value,
        slots=mc_slots.value,
        batches=mc_batches.value,
        seed=mc_seed.value,
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_rec.row_assignment(_r["table"], _r["hit rate"], _r["best fixed table"])
                ),
                gui.facts(_r["facts"]),
                mo.accordion({"last batch: raw id -> row": gui.facts(_r["last batch"])}),
            ]
        )
    )
    gui.demo(
        topic.managed_collisions,
        _out,
        note="16 ids per batch, drawn from 400 ids with power-law popularity and scattered over a space of a million. LFU settles on the most frequent ids and stays close to the best fixed table; LRU keeps whatever came last and churns. The last row never gets an owner: it is the shared fallback.",
    )


@app.cell
def _(mo):
    im_features = mo.ui.slider(4, 64, step=4, value=16, label="in_features", show_value=True)
    im_layers = mo.ui.slider(1, 4, value=2, label="num_layers", show_value=True)
    im_rank = mo.ui.slider(1, 16, value=4, label="low_rank", show_value=True)
    mo.hstack([im_features, im_layers, im_rank], justify="start", gap=2)
    return im_features, im_layers, im_rank


@app.cell
def _(Unavailable, gui, im_features, im_layers, im_rank, mo, topic, viz):
    _r = gui.run(
        topic.interaction_modules,
        in_features=im_features.value,
        num_layers=im_layers.value,
        low_rank=im_rank.value,
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        _r["parameters"],
                        ylabel="parameters",
                        title="cross networks: parameters for the same input",
                        horizontal=True,
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.interaction_modules,
        _out,
        note="CrossNet grows with in_features², LowRankCrossNet with 2·in_features·rank, VectorCrossNet only linearly. Note the FM line: torchrec's FactorizationMachine multiplies every scalar of the flattened input with every other, which is not the textbook FM of dot products between different features.",
    )


if __name__ == "__main__":
    app.run()
