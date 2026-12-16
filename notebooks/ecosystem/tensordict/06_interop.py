import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="tensordict/06 · Functional calls, vmap, compile and sharing between processes",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.tensordict import t06_interop as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    fc_seed = mo.ui.number(0, 999, value=0, label="seed")
    fc_seed
    return (fc_seed,)


@app.cell
def _(fc_seed, gui, topic):
    gui.demo(topic.functional_calls, gui.facts(gui.run(topic.functional_calls, seed=fc_seed.value)))


@app.cell
def _(gui, topic):
    gui.demo(
        topic.params_module,
        gui.facts(gui.run(topic.params_module)),
        note="The plain TensorDict attribute is missing from the state_dict: it would not be saved.",
    )


@app.cell
def _(mo):
    vm_models = mo.ui.slider(1, 64, value=8, label="models", show_value=True)
    vm_batch = mo.ui.slider(1, 512, value=32, label="inputs", show_value=True)
    mo.hstack([vm_models, vm_batch], justify="start", gap=2)
    return vm_batch, vm_models


@app.cell
def _(gui, topic, vm_batch, vm_models):
    gui.demo(
        topic.vmapping,
        gui.facts(gui.run(topic.vmapping, models=vm_models.value, batch=vm_batch.value)),
    )


@app.cell
def _(gui, mo):
    ens_copies = mo.ui.slider(2, 16, value=5, label="copies", show_value=True)
    ens_steps = mo.ui.slider(20, 1000, step=20, value=200, label="steps", show_value=True)
    ens_lr = mo.ui.dropdown(["0.003", "0.01", "0.03", "0.1"], value="0.03", label="lr")
    ens_seed = mo.ui.number(0, 999, value=0, label="seed")
    ens_tb = mo.ui.switch(value=False, label="log to TensorBoard")
    ens_button = gui.run_button("Train the ensemble")
    mo.hstack([ens_copies, ens_steps, ens_lr, ens_seed, ens_tb, ens_button], justify="start", gap=2)
    return ens_button, ens_copies, ens_lr, ens_seed, ens_steps, ens_tb


@app.cell
def _(
    ens_button,
    ens_copies,
    ens_lr,
    ens_seed,
    ens_steps,
    ens_tb,
    gui,
    mo,
    topic,
    viz,
):
    def _render(records):
        import torch

        _curves = [r.curves for r in records if r.curves is not None]
        _loss = gui.figure(
            viz.line_chart({"mean squared error": [r.loss for r in records]}, logy=True)
        )
        if not _curves:
            return _loss
        _c = _curves[-1]
        return mo.vstack(
            [
                gui.figure(
                    viz.eco_tensordict.ensemble_curves(
                        _c["x"].tolist(),
                        _c["members"].tolist(),
                        target=torch.sin(_c["x"]).tolist(),
                        points=(_c["data_x"].tolist(), _c["data_y"].tolist()),
                        title=f"{len(_c['members'])} members after {len(records)} steps",
                    )
                ),
                _loss,
            ]
        )

    if ens_button.value:
        from torch_tour.tb import make_writer

        _writer = make_writer("tensordict/06") if ens_tb.value else None
        _records = gui.live(
            gui.run(
                topic.train_ensemble,
                copies=ens_copies.value,
                steps=ens_steps.value,
                lr=float(ens_lr.value),
                seed=ens_seed.value,
                writer=_writer,
            ),
            _render,
            every=25,
            title="Training the ensemble",
        )
        if _writer is not None:
            _writer.close()
        _out = _render(_records)
    else:
        _out = mo.md("*Press the button to train.*")
    gui.demo(
        topic.train_ensemble,
        _out,
        note=(
            "The members agree on the two clusters of training points and spread apart in "
            "the gap between them and beyond the data."
        ),
    )


@app.cell
def _(gui, mo):
    comp_backend = mo.ui.dropdown(
        ["eager", "aot_eager", "inductor"], value="eager", label="torch.compile backend"
    )
    comp_batch = mo.ui.slider(1, 64, value=5, label="batch", show_value=True)
    comp_button = gui.run_button("Compile and export")
    mo.hstack([comp_backend, comp_batch, comp_button], justify="start", gap=2)
    return comp_backend, comp_batch, comp_button


@app.cell
def _(Unavailable, comp_backend, comp_batch, comp_button, gui, mo, topic):
    if comp_button.value:
        _c = gui.run(topic.compile_and_export, backend=comp_backend.value, batch=comp_batch.value)
        _out = (
            gui.facts(_c)
            if isinstance(_c, Unavailable)
            else mo.vstack(
                [
                    mo.md(f"```python\n{_c['exported graph']}\n```"),
                    gui.facts({k: v for k, v in _c.items() if k != "exported graph"}),
                ]
            )
        )
    else:
        _out = mo.md("*Compiling takes a second or more: press the button.*")
    gui.demo(topic.compile_and_export, _out)


@app.cell
def _(Unavailable, gui, mo, topic):
    _f = gui.run(topic.fx_trace)
    gui.demo(
        topic.fx_trace,
        _f
        if isinstance(_f, Unavailable)
        else mo.vstack(
            [
                mo.md(f"```\n{_f['graph']}\n```"),
                gui.facts({k: v for k, v in _f.items() if k != "graph"}),
            ]
        ),
    )


@app.cell
def _(gui, mo):
    share_method = mo.ui.dropdown(
        ["share_memory_", "memmap_", "map"], value="share_memory_", label="method"
    )
    share_workers = mo.ui.slider(1, 4, value=2, label="workers", show_value=True)
    share_button = gui.run_button("Start the workers")
    mo.hstack([share_method, share_workers, share_button], justify="start", gap=2)
    return share_button, share_method, share_workers


@app.cell
def _(gui, mo, share_button, share_method, share_workers, topic):
    _out = (
        gui.facts(
            gui.run(
                topic.share_between_processes,
                method=share_method.value,
                workers=share_workers.value,
            )
        )
        if share_button.value
        else mo.md("*Each worker process takes a few seconds to start: press the button.*")
    )
    gui.demo(topic.share_between_processes, _out)


if __name__ == "__main__":
    app.run()
