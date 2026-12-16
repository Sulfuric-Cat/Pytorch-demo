import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="tensordict/02 · tensorclass, TypedTensorDict and non-tensor data",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui
    from torch_tour.ecosystem.tensordict import t02_tensorclass as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    tc_batch = mo.ui.slider(1, 8, value=4, label="batch", show_value=True)
    tc_index = mo.ui.slider(0, 7, value=1, label="index", show_value=True)
    mo.hstack([tc_batch, tc_index], justify="start", gap=2)
    return tc_batch, tc_index


@app.cell
def _(gui, mo, tc_batch, tc_index, topic):
    _i = min(tc_index.value, tc_batch.value - 1)
    gui.demo(
        topic.tensorclass_basics,
        mo.vstack(
            [
                mo.md(f"index used: `{_i}` (clamped to the batch)"),
                gui.facts(gui.run(topic.tensorclass_basics, batch=tc_batch.value, index=_i)),
            ]
        ),
    )


@app.cell
def _(mo):
    flag_choice = mo.ui.dropdown(
        ["none", "autocast", "nocast", "tensor_only", "frozen", "shadow"],
        value="none",
        label="class flag",
    )
    flag_choice
    return (flag_choice,)


@app.cell
def _(flag_choice, gui, topic):
    gui.demo(
        topic.class_flags,
        gui.facts(gui.run(topic.class_flags, flag=flag_choice.value)),
        note=(
            "Record is built from x=np.array([1., 2.]), count=torch.tensor(3), label='cat'. "
            "The type in brackets is what the field holds afterwards."
        ),
    )


@app.cell
def _(mo):
    typed_missing = mo.ui.switch(value=False, label="leave out the 'vel' field")
    typed_missing
    return (typed_missing,)


@app.cell
def _(gui, topic, typed_missing):
    gui.demo(
        topic.typed_tensordict,
        gui.facts(gui.run(topic.typed_tensordict, missing_field=typed_missing.value)),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.tensor_attrs, gui.facts(gui.run(topic.tensor_attrs)))


@app.cell
def _(mo):
    nt_op = mo.ui.dropdown(
        [
            "td (as stored)",
            "td[1]",
            "td[1:3]",
            "torch.stack([td, td])",
            "td.reshape(2, 2)",
            "td.unsqueeze(0)",
            "td.clone()",
        ],
        value="td[1]",
        label="operation",
    )
    nt_op
    return (nt_op,)


@app.cell
def _(Unavailable, gui, mo, nt_op, topic):
    _n = gui.run(topic.non_tensor_entries, operation=nt_op.value)
    gui.demo(
        topic.non_tensor_entries,
        _n
        if isinstance(_n, Unavailable)
        else mo.vstack(
            [
                mo.md(f"**{_n['operation']}** → batch_size `{_n['batch_size']}`"),
                gui.table(_n["rows"]),
                gui.facts({k: v for k, v in _n.items() if k not in ("rows", "operation")}),
            ]
        ),
        note=(
            "Compare the 'stored as' columns: a NonTensorData becomes a stack when stacked "
            "or unsqueezed, a MetaData stays one value, an UnbatchedTensor keeps its shape."
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.non_tensor_by_hand, gui.facts(gui.run(topic.non_tensor_by_hand)))


@app.cell
def _(gui, topic):
    gui.demo(
        topic.stack_flags,
        gui.facts(gui.run(topic.stack_flags)),
        note=(
            "The deprecated directions (list_to_stack off, capture on) are not used; their "
            "replacements, set_non_tensor and NonTensorStack.data, are shown instead."
        ),
    )


if __name__ == "__main__":
    app.run()
