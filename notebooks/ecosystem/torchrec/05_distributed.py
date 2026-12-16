import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchrec/05 · Sharding, distributed training and inference",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchrec import t05_distributed as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    sp_world = mo.ui.slider(1, 8, value=4, label="world_size", show_value=True)
    sp_device = mo.ui.dropdown(["cpu", "cuda"], value="cpu", label="compute_device (planning only)")
    sp_force = mo.ui.dropdown(
        [
            "auto",
            "table_wise",
            "column_wise",
            "table_column_wise",
            "data_parallel",
            "row_wise",
            "table_row_wise",
            "grid_shard",
        ],
        value="auto",
        label="force sharding type",
    )
    sp_reserve = mo.ui.dropdown(
        ["fixed", "heuristical"], value="fixed", label="storage reservation"
    )
    mo.hstack([sp_world, sp_device, sp_force, sp_reserve], justify="start", gap=2)
    return sp_device, sp_force, sp_reserve, sp_world


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    sp_device,
    sp_force,
    sp_reserve,
    sp_world,
    topic,
    viz,
):
    _r = gui.run(
        topic.sharding_plan,
        world_size=sp_world.value,
        compute_device=sp_device.value,
        force=sp_force.value,
        reservation=sp_reserve.value,
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_rec.sharding_grid(
                        _r["shards"], sp_world.value, _r["memory per rank (MiB)"]
                    )
                ),
                gui.facts(_r["facts"]),
                mo.accordion(
                    {
                        "print(plan)": mo.plain_text(_r["plan text"]),
                        "every shard": gui.table(
                            [
                                {_k: _v for _k, _v in _s.items() if not _k.startswith("shard_")}
                                for _s in _r["shards"]
                            ]
                        ),
                    }
                ),
            ]
        )
    )
    gui.demo(
        topic.sharding_plan,
        _out,
        note="Five tables of 64 columns with 2 million down to 1,000 rows. On CPU the planner places whole tables and balances the estimated time; switch to cuda (no GPU is needed to plan) and it splits the biggest table by rows across all ranks. Forcing a row-wise type on CPU shows why it is unavailable there.",
    )


@app.cell
def _(mo):
    pp_device = mo.ui.dropdown(["cpu", "cuda"], value="cuda", label="compute_device")
    pp_world = mo.ui.slider(2, 8, value=4, label="world_size", show_value=True)
    pp_table = mo.ui.dropdown(["t0", "t1", "t2", "t3", "t4"], value="t0", label="options for table")
    pp_props = mo.ui.slider(1, 10, value=4, label="proposals", show_value=True)
    mo.hstack([pp_device, pp_world, pp_table, pp_props], justify="start", gap=2)
    return pp_device, pp_props, pp_table, pp_world


@app.cell
def _(Unavailable, gui, mo, pp_device, pp_props, pp_table, pp_world, topic):
    _r = gui.run(
        topic.planner_pipeline,
        compute_device=pp_device.value,
        world_size=pp_world.value,
        table=pp_table.value,
        proposals=pp_props.value,
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.facts(_r["facts"]),
                mo.md("**Enumerated options** (estimated time and memory per option):"),
                gui.table(_r["options"]),
                mo.md("**Proposals**, each partitioned and scored by its slowest rank:"),
                gui.table(_r["proposals"]),
            ]
        )
    )
    gui.demo(
        topic.planner_pipeline,
        _out,
        note="On GPUs the kernels differ by where the table lives: fused (all in GPU memory), fused_uvm (in host memory, slow) and fused_uvm_caching (host memory with a GPU cache). data_parallel looks terrible for a big table because every rank would all-reduce the full table's gradient. The reservation only shrinks HBM: on a CPU topology nothing is reserved.",
    )


@app.cell
def _(gui, mo):
    dm_world = mo.ui.slider(2, 4, value=2, label="processes", show_value=True)
    dm_type = mo.ui.dropdown(
        ["table_wise", "column_wise", "table_column_wise", "data_parallel"],
        value="table_wise",
        label="sharding type",
    )
    dm_steps = mo.ui.slider(1, 20, value=5, label="steps", show_value=True)
    # Starting processes and forming a gloo group takes several seconds.
    dm_button = gui.run_button("Launch")
    mo.hstack([dm_world, dm_type, dm_steps, dm_button], justify="start", gap=2)
    return dm_button, dm_steps, dm_type, dm_world


@app.cell
def _(
    Unavailable,
    dm_button,
    dm_steps,
    dm_type,
    dm_world,
    gui,
    mo,
    topic,
    viz,
):
    def _launch():
        _r = gui.run(
            topic.dmp_training,
            world_size=dm_world.value,
            sharding_type=dm_type.value,
            steps=dm_steps.value,
        )
        if isinstance(_r, Unavailable):
            return _r
        _shards = [
            {
                "table": _t,
                "sharding type": dm_type.value,
                "rank": _o["rank"],
                "rows": _o["rows"],
                "cols": _o["cols"],
            }
            for _t, _owners in _r["owners"].items()
            for _o in _owners
        ]
        return mo.vstack(
            [
                gui.figure(
                    viz.line_chart(
                        {f"rank {_k}": _v for _k, _v in _r["losses"].items()},
                        xlabel="step",
                        ylabel="loss on the rank's own batch",
                        title="training loss per rank",
                    )
                ),
                gui.facts(_r["facts"]),
                gui.table(_shards),
                mo.accordion({"print(plan)": mo.plain_text(_r["plan text"])}),
            ]
        )

    _out = _launch() if dm_button.value else mo.md("*Press **Launch** to start the processes.*")
    gui.demo(
        topic.dmp_training,
        _out,
        note="Tables have 16 columns, so column-wise sharding gives each rank 8 of them. The final parameters equal a single process trained on all ranks' batches, which is the definition of correct data plus model parallelism. data_parallel prints an fbgemm autograd warning in the worker log; the numbers still match here.",
    )


@app.cell
def _(mo):
    qi_dtype = mo.ui.dropdown(["int8", "int4", "fp16"], value="int8", label="quantization dtype")
    qi_dim = mo.ui.dropdown({"16": 16, "64": 64, "128": 128}, value="64", label="embedding_dim")
    qi_world = mo.ui.slider(1, 3, value=2, label="inference devices", show_value=True)
    mo.hstack([qi_dtype, qi_dim, qi_world], justify="start", gap=2)
    return qi_dim, qi_dtype, qi_world


@app.cell
def _(Unavailable, gui, mo, qi_dim, qi_dtype, qi_world, topic, viz):
    _r = gui.run(
        topic.quantized_inference, dtype=qi_dtype.value, dim=qi_dim.value, world_size=qi_world.value
    )
    if isinstance(_r, Unavailable):
        _out = _r
    else:
        _parts = [gui.facts(_r["facts"])]
        if _r["layout"] is not None:
            _parts.insert(
                0,
                gui.figure(
                    viz.eco_rec.byte_layout(_r["layout"], f"one stored {qi_dtype.value} row")
                ),
            )
        _out = mo.vstack(_parts)
    gui.demo(
        topic.quantized_inference,
        _out,
        note="int8 keeps a quarter of the fp32 bytes plus 4 bytes of scale and bias per row, int4 an eighth (two codes per byte), and every row is padded to 16 bytes. The sharded model returns its keys grouped by the rank that owns them, so outputs are compared key by key.",
    )


if __name__ == "__main__":
    app.run()
