import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="tensordict/01 · TensorDict basics: batch size, keys, indexing",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.tensordict import t01_basics as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    build_auto = mo.ui.switch(value=True, label="auto_batch_size in the from_* helpers")
    build_auto
    return (build_auto,)


@app.cell
def _(Unavailable, build_auto, gui, topic):
    _c = gui.run(topic.construction, auto_batch_size=build_auto.value)
    gui.demo(
        topic.construction,
        _c
        if isinstance(_c, Unavailable)
        else gui.table(
            [
                {
                    "constructor": name,
                    "type": info["type"],
                    "batch_size": info["batch_size"],
                    "leaves (full shapes)": info["leaves"],
                }
                for name, info in _c.items()
            ]
        ),
        note=(
            "Switch auto_batch_size off and the from_* helpers return an empty batch size: "
            "the data is the same, only the shared leading dims are no longer declared."
        ),
    )


@app.cell
def _(mo):
    rule_envs = mo.ui.slider(1, 6, value=3, label="environments", show_value=True)
    rule_steps = mo.ui.slider(1, 6, value=4, label="time steps", show_value=True)
    rule_dims = mo.ui.slider(0, 2, value=2, label="batch dims to keep", show_value=True)
    mo.hstack([rule_envs, rule_steps, rule_dims], justify="start", gap=2)
    return rule_dims, rule_envs, rule_steps


@app.cell
def _(Unavailable, gui, mo, rule_dims, rule_envs, rule_steps, topic, viz):
    _r = gui.run(
        topic.batch_size_rule,
        envs=rule_envs.value,
        steps=rule_steps.value,
        batch_dims=rule_dims.value,
    )
    gui.demo(
        topic.batch_size_rule,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_tensordict.batch_layout(
                        _r["layout"],
                        title=f"batch_size = {_r[f'batch_size set to the first {rule_dims.value} dims']}",
                    )
                ),
                gui.facts({k: v for k, v in _r.items() if k not in ("layout", "leaf shapes")}),
            ]
        ),
        note=(
            "Blue columns are the batch dims every entry shares; gray ones belong to each "
            "entry alone. With equal environments and steps the swapped batch size is "
            "replaced by one that is plainly too long."
        ),
    )


@app.cell
def _(Unavailable, gui, mo, topic, viz):
    _k = gui.run(topic.nested_keys)
    gui.demo(
        topic.nested_keys,
        _k
        if isinstance(_k, Unavailable)
        else mo.vstack(
            [
                mo.mermaid(viz.eco_tensordict.key_tree_mermaid(_k["tree"])),
                gui.facts({k: v for k, v in _k.items() if k != "tree"}),
            ]
        ),
        note="Leaves show their feature shape; the batch dims (3, 4) are shared by all.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.locking, gui.facts(gui.run(topic.locking)))


@app.cell
def _(mo):
    index_choice = mo.ui.dropdown(
        [
            "td[0]",
            "td[:, 1:3]",
            "td[..., -1]",
            "td[None]",
            "td[torch.tensor([2, 0])]",
            "td[action == 0] (boolean mask)",
        ],
        value="td[0]",
        label="index",
    )
    index_choice
    return (index_choice,)


@app.cell
def _(gui, index_choice, topic):
    gui.demo(
        topic.indexing,
        gui.facts(gui.run(topic.indexing, index=index_choice.value)),
        note=(
            "Integer tensors and masks copy (no shared memory); integers, slices, None and "
            "Ellipsis give views."
        ),
    )


@app.cell
def _(mo):
    reshape_choice = mo.ui.dropdown(
        [
            "reshape(-1)",
            "view(12)",
            "permute(1, 0)",
            "transpose(0, 1)",
            "unsqueeze(0)",
            "unsqueeze(-1).squeeze(-1)",
            "flatten(0, 1)",
            "flatten(0, 1).unflatten(0, (2, 6))",
            "expand(2, 3, 4)",
        ],
        value="reshape(-1)",
        label="operation",
    )
    reshape_choice
    return (reshape_choice,)


@app.cell
def _(gui, reshape_choice, topic):
    gui.demo(topic.reshaping, gui.facts(gui.run(topic.reshaping, op=reshape_choice.value)))


@app.cell
def _(mo):
    apply_scale = mo.ui.slider(-3.0, 3.0, step=0.5, value=2.0, label="scale", show_value=True)
    apply_scale
    return (apply_scale,)


@app.cell
def _(apply_scale, gui, topic):
    gui.demo(
        topic.apply_family,
        gui.facts(gui.run(topic.apply_family, scale=apply_scale.value)),
    )


@app.cell
def _(mo):
    arith_dim = mo.ui.dropdown(
        ["0", "1", "(0, 1)", '"feature"', "None (all)"], value="0", label="sum over dim"
    )
    arith_dim
    return (arith_dim,)


@app.cell
def _(arith_dim, gui, topic):
    gui.demo(topic.arithmetic, gui.facts(gui.run(topic.arithmetic, dim=arith_dim.value)))


@app.cell
def _(mo):
    group_n = mo.ui.slider(2, 30, value=10, label="rows", show_value=True)
    group_k = mo.ui.slider(1, 6, value=3, label="distinct tasks", show_value=True)
    group_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([group_n, group_k, group_seed], justify="start", gap=2)
    return group_k, group_n, group_seed


@app.cell
def _(Unavailable, group_k, group_n, group_seed, gui, mo, topic, viz):
    _g = gui.run(topic.grouping, n=group_n.value, groups=group_k.value, seed=group_seed.value)
    gui.demo(
        topic.grouping,
        _g
        if isinstance(_g, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        {f"task {k}": v for k, v in _g["mean reward per group"].items()},
                        ylabel="mean reward",
                    )
                ),
                gui.facts(_g),
            ]
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.editing, gui.facts(gui.run(topic.editing)))


@app.cell
def _(gui, topic):
    gui.demo(topic.converting_back, gui.facts(gui.run(topic.converting_back)))


@app.cell
def _(mo):
    util_repeat = mo.ui.slider(1, 200, value=50, label="timeit repetitions", show_value=True)
    util_repeat
    return (util_repeat,)


@app.cell
def _(gui, topic, util_repeat):
    gui.demo(topic.utilities, gui.facts(gui.run(topic.utilities, repeat=util_repeat.value)))


if __name__ == "__main__":
    app.run()
