import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/45 · DeviceMesh, DTensor and FSDP2",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t45_dtensor_fsdp as topic
    from torch_tour.env import Unavailable

    def on_ranks(output, *workers):
        """The demo function only launches processes; the code that matters runs
        inside them, so show it under the output."""
        code = mo.vstack([gui.code(worker) for worker in workers])
        return mo.vstack([output, mo.accordion({"Code that runs on every rank": code})])

    def gated(button, fn, render, *workers, **kwargs):
        """Launching processes takes a few seconds, so it waits for the button."""
        if not button.value:
            return on_ranks(mo.md("*Press the button to launch the processes.*"), *workers)
        result = gui.run(fn, **kwargs)
        if isinstance(result, Unavailable):
            return result
        return on_ranks(render(result), *workers)

    return Unavailable, gated, gui, mo, on_ranks, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo):
    mesh_dp = mo.ui.slider(1, 2, value=2, label="dp (rows)", show_value=True)
    mesh_tp = mo.ui.slider(1, 4, value=2, label="tp (columns)", show_value=True)
    mesh_button = gui.run_button("Build the mesh")
    mo.hstack([mesh_dp, mesh_tp, mesh_button], justify="start", gap=2)
    return mesh_button, mesh_dp, mesh_tp


@app.cell
def _(gated, gui, mesh_button, mesh_dp, mesh_tp, mo, topic, viz):
    def _show(_m):
        return mo.vstack(
            [
                gui.figure(viz.distributed.device_mesh_grid(_m["mesh"], _m["names"])),
                gui.facts({_k: _v for _k, _v in _m.items() if _k != "ranks"}),
                gui.table(_m["ranks"]),
            ]
        )

    gui.demo(
        topic.device_mesh_layout,
        gated(
            mesh_button,
            topic.device_mesh_layout,
            _show,
            topic.mesh_worker,
            dp=mesh_dp.value,
            tp=mesh_tp.value,
        ),
        note="Each row of the mesh is one 'tp' process group and each column one 'dp' group; `get_group(name)` hands a rank the group along that dimension. The all_reduce over 'tp' adds up only the ranks of the row.",
    )


@app.cell
def _(gui, mo):
    place_world = mo.ui.slider(2, 4, value=2, label="ranks", show_value=True)
    place_rows = mo.ui.slider(2, 8, value=6, label="rows", show_value=True)
    place_button = gui.run_button("Distribute the matrix")
    mo.hstack([place_world, place_rows, place_button], justify="start", gap=2)
    return place_button, place_rows, place_world


@app.cell
def _(gated, gui, mo, place_button, place_rows, place_world, topic, viz):
    def _show(_p):
        _shapes = [
            {"placement": _k, **{f"rank {_r}": _s for _r, _s in enumerate(_v["local shapes"])}}
            for _k, _v in _p["placements"].items()
        ]
        _partial = _p["placements"]["Partial()"]["local"]
        return mo.vstack(
            [
                gui.figure(
                    viz.distributed.placement_grids(
                        {_k: _v["owner"] for _k, _v in _p["placements"].items()}, _p["global"]
                    )
                ),
                mo.md("**Local shapes** (`to_local()`)"),
                gui.table(_shapes),
                mo.md("**Partial(): the summands each rank holds**"),
                gui.figure(
                    viz.distributed.rank_tensors(
                        {"to_local(), flattened": [_t.flatten() for _t in _partial]}, cell=0.36
                    )
                ),
                mo.md("**What `redistribute` sends** (counted with `CommDebugMode`)"),
                gui.table(_p["redistribute"]),
                gui.facts(
                    {
                        "Replicate() -> Partial()": _p["Replicate() -> Partial()"],
                        "full_tensor() correct": _p["full_tensor() correct"],
                        "distribute_tensor of rank-specific data": _p[
                            "distribute_tensor of rank-specific data"
                        ],
                        **_p["placement predicates"],
                    }
                ),
            ]
        )

    gui.demo(
        topic.dtensor_placements,
        gated(
            place_button,
            topic.dtensor_placements,
            _show,
            topic.placements_worker,
            world_size=place_world.value,
            rows=place_rows.value,
        ),
        note="Color says which rank stores an element. With 4 ranks a fifth panel shards over a 2×2 mesh. Pick a row count that does not divide by the ranks: the last ranks get fewer rows, as with `torch.chunk`. On gloo, Shard(0) → Shard(1) is done with all_gather plus local slicing (gloo has no all_to_all for this path).",
    )


@app.cell
def _(gui, mo):
    ops_world = mo.ui.slider(2, 4, value=2, label="ranks", show_value=True)
    ops_button = gui.run_button("Compute on DTensors")
    mo.hstack([ops_world, ops_button], justify="start", gap=2)
    return ops_button, ops_world


@app.cell
def _(gated, gui, mo, ops_button, ops_world, topic):
    def _show(_o):
        return mo.vstack(
            [
                gui.facts(
                    {
                        _k: _v
                        for _k, _v in _o.items()
                        if _k not in ("factories (rank 0)", "visualize_sharding(Shard(1))")
                    }
                ),
                mo.md("**visualize_sharding** (printed by rank 0)"),
                mo.plain_text(_o["visualize_sharding(Shard(1))"]),
                mo.md("**Factory functions**, placements `[Shard(0)]`"),
                gui.table(_o["factories (rank 0)"]),
            ]
        )

    gui.demo(
        topic.dtensor_ops,
        gated(ops_button, topic.dtensor_ops, _show, topic.ops_worker, world_size=ops_world.value),
        note="The loss and gradients agree with ordinary tensors to float32 rounding. `rand` and `randn` need DTensor's RNG tracker, which only supports CUDA-like devices, so on a CPU mesh they stop with a bare AssertionError.",
    )


@app.cell
def _(gui):
    module_button = gui.run_button("Run distribute_module")
    module_button
    return (module_button,)


@app.cell
def _(gated, gui, module_button, topic):
    gui.demo(
        topic.distribute_module_demo,
        gated(
            module_button,
            topic.distribute_module_demo,
            gui.table,
            topic.distribute_module_worker,
        ),
    )


@app.cell
def _(gui, mo):
    tp_world = mo.ui.slider(2, 4, value=2, label="ranks", show_value=True)
    tp_button = gui.run_button("Parallelize and compare")
    mo.hstack([tp_world, tp_button], justify="start", gap=2)
    return tp_button, tp_world


@app.cell
def _(gated, gui, mo, topic, tp_button, tp_world):
    def _show(_t):
        return mo.vstack(
            [
                gui.table(_t["checks"]),
                mo.md("**Parameters of the Colwise/Rowwise MLP, rank 0 and last rank**"),
                gui.table(_t["parameters (rank 0)"] + _t["parameters (last rank)"]),
            ]
        )

    gui.demo(
        topic.tensor_parallel,
        gated(
            tp_button,
            topic.tensor_parallel,
            _show,
            topic.tensor_parallel_worker,
            topic.Block,
            world_size=tp_world.value,
        ),
        note="Colwise then Rowwise needs one all_reduce per forward; sequence parallelism trades it for an all_gather before and a reduce_scatter after. The differences are float32 rounding.",
    )


@app.cell
def _(gui, mo):
    fsdp_world = mo.ui.slider(2, 4, value=2, label="processes", show_value=True)
    fsdp_steps = mo.ui.slider(5, 80, step=5, value=30, label="steps", show_value=True)
    fsdp_lr = mo.ui.slider(0.02, 0.3, step=0.02, value=0.1, label="lr", show_value=True)
    fsdp_tb = mo.ui.switch(value=False, label="log rank 0 to TensorBoard")
    fsdp_button = gui.run_button("Train with FSDP2")
    mo.hstack([fsdp_world, fsdp_steps, fsdp_lr, fsdp_tb, fsdp_button], justify="start", gap=2)
    return fsdp_button, fsdp_lr, fsdp_steps, fsdp_tb, fsdp_world


@app.cell
def _(
    Unavailable,
    fsdp_button,
    fsdp_lr,
    fsdp_steps,
    fsdp_tb,
    fsdp_world,
    gui,
    mo,
    on_ranks,
    topic,
    viz,
):
    def _render(records):
        _steps = [_r for _r in records if _r["kind"] == "step"]
        _summary = next((_r for _r in records if _r["kind"] == "summary"), None)
        _series = {
            f"rank {_k}": [_r["loss"] for _r in _steps if _r["rank"] == _k]
            for _k in sorted({_r["rank"] for _r in _steps})
        }
        _parts = []
        if _summary is not None:
            _series["single process, full batch"] = _summary["reference losses"]
        if _series:
            _parts.append(gui.figure(viz.line_chart(_series, ylabel="loss")))
        if _summary is not None:
            _parts += [
                gui.figure(viz.distributed.fsdp_shards(_summary["shards"], fsdp_world.value)),
                gui.facts(
                    {
                        _k: _v
                        for _k, _v in _summary.items()
                        if _k not in ("kind", "reference losses", "shards")
                    }
                ),
            ]
        return mo.vstack(_parts)

    if fsdp_button.value:
        try:
            _records = gui.live(
                topic.fsdp2_training(
                    world_size=fsdp_world.value,
                    steps=fsdp_steps.value,
                    lr=fsdp_lr.value,
                    tensorboard=fsdp_tb.value,
                ),
                _render,
                every=2 * fsdp_world.value,
                title=f"FSDP2 on {fsdp_world.value} processes",
            )
            _out = on_ranks(_render(_records), topic.fsdp_train_worker)
        except Unavailable as _err:
            _out = _err
    else:
        _out = on_ranks(
            mo.md("*Press the button to launch the processes.*"), topic.fsdp_train_worker
        )
    gui.demo(
        topic.fsdp2_training,
        _out,
        note="Every parameter is split along dim 0; a 3-row layer over 2 ranks gives 2 rows and 1 row. Each rank's loss is on its slice of the batch; the final weights match single-process training on the full batch.",
    )


@app.cell
def _(gui):
    life_button = gui.run_button("Follow the parameters")
    life_button
    return (life_button,)


@app.cell
def _(gated, gui, life_button, mo, topic):
    gui.demo(
        topic.fsdp2_lifecycle,
        gated(
            life_button,
            topic.fsdp2_lifecycle,
            lambda _l: mo.vstack(
                [
                    gui.table(_l["states"]),
                    gui.facts({_k: _v for _k, _v in _l.items() if _k != "states"}),
                ]
            ),
            topic.fsdp_lifecycle_worker,
        ),
        note="A sharded parameter is a DTensor holding this rank's rows; while unsharded it is a plain Parameter with the full shape.",
    )


@app.cell
def _(gui):
    policy_button = gui.run_button("Try each policy")
    policy_button
    return (policy_button,)


@app.cell
def _(gated, gui, policy_button, topic):
    gui.demo(
        topic.fsdp2_policies,
        gated(policy_button, topic.fsdp2_policies, gui.table, topic.fsdp_policies_worker),
        note="bfloat16 compute changes the output in the third digit; the sharded weights and gradients stay float32. On a CPU-only machine offloading changes nothing visible, and `pin_memory=True` fails because pinning needs an accelerator.",
    )


@app.cell
def _(gui):
    state_button = gui.run_button("Build state dicts")
    state_button
    return (state_button,)


@app.cell
def _(gated, gui, state_button, topic):
    gui.demo(
        topic.fsdp2_state_dict,
        gated(state_button, topic.fsdp2_state_dict, gui.table, topic.fsdp_state_dict_worker),
        note="With `cpu_offload=True` the full state dict exists only on rank 0; rank 1 gets an empty dict and still ends with the right weights through `broadcast_from_rank0`.",
    )


if __name__ == "__main__":
    app.run()
