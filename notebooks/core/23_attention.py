import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/23 · Attention and transformers",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, tb, training, viz
    from torch_tour.core import t23_attention as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, tb, topic, training, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    sd_q = mo.ui.slider(1, 8, value=4, label="query_len", show_value=True)
    sd_k = mo.ui.slider(2, 10, value=6, label="key_len", show_value=True)
    sd_heads = mo.ui.dropdown(["1", "2", "4"], value="2", label="query heads")
    sd_kv = mo.ui.dropdown(["1", "2", "4"], value="2", label="key/value heads (GQA when fewer)")
    sd_mask = mo.ui.dropdown(["none", "bool", "additive"], value="none", label="attn_mask")
    sd_causal = mo.ui.switch(value=False, label="is_causal")
    sd_scale = mo.ui.slider(
        0.0, 2.0, step=0.05, value=0.0, label="scale (0 = 1/√d)", show_value=True
    )
    sd_drop = mo.ui.slider(0.0, 0.8, step=0.1, value=0.0, label="dropout_p", show_value=True)
    mo.hstack(
        [sd_q, sd_k, sd_heads, sd_kv, sd_mask, sd_causal, sd_scale, sd_drop],
        justify="start",
        gap=1,
        wrap=True,
    )
    return sd_causal, sd_drop, sd_heads, sd_k, sd_kv, sd_mask, sd_q, sd_scale


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    sd_causal,
    sd_drop,
    sd_heads,
    sd_k,
    sd_kv,
    sd_mask,
    sd_q,
    sd_scale,
    topic,
    viz,
):
    _r = gui.run(
        topic.sdpa_by_hand,
        query_len=sd_q.value,
        key_len=sd_k.value,
        heads=int(sd_heads.value),
        kv_heads=int(sd_kv.value),
        mask=sd_mask.value,
        is_causal=sd_causal.value,
        scale=sd_scale.value,
        dropout_p=sd_drop.value,
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.token_matrices(
                        {f"head {_i}": _w for _i, _w in enumerate(_r["weights"])},
                        [f"q{_i}" for _i in range(sd_q.value)],
                        [f"k{_i}" for _i in range(sd_k.value)],
                        vmax=None if sd_drop.value else 1.0,
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.sdpa_by_hand,
        _out,
        note="Each row is one query's weights over the keys. A larger `scale` sharpens the rows, a smaller one flattens them. A boolean mask removes the last two keys; the additive mask only fades distant keys. With dropout the rows no longer sum to 1 (the color scale then follows the data).",
    )


@app.cell
def _(mo):
    mc_len = mo.ui.slider(3, 8, value=5, label="sequence length", show_value=True)
    mc_len
    return (mc_len,)


@app.cell
def _(Unavailable, gui, mc_len, mo, topic, viz):
    _r = gui.run(topic.mask_conventions, length=mc_len.value)
    _labels = [str(_i) for _i in range(mc_len.value)]
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.nn.token_matrices(_r["maps"], _labels, _labels, columns=3)),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.mask_conventions,
        _out,
        note="Top row: three ways to get the same causal pattern. Bottom left: the SDPA-style boolean mask given to MultiheadAttention selects the opposite triangle, and its last query has no key left (NaN, drawn as 0).",
    )


@app.cell
def _(mo):
    mh_heads = mo.ui.dropdown(["1", "2", "4", "8"], value="4", label="num_heads")
    mh_bf = mo.ui.switch(value=True, label="batch_first")
    mh_kdim = mo.ui.slider(0, 12, value=0, label="kdim (0 = embed_dim)", show_value=True)
    mh_vdim = mo.ui.slider(0, 12, value=0, label="vdim (0 = embed_dim)", show_value=True)
    mh_bias = mo.ui.switch(value=False, label="add_bias_kv")
    mh_zero = mo.ui.switch(value=False, label="add_zero_attn")
    mh_avg = mo.ui.switch(value=False, label="average_attn_weights")
    mh_pad = mo.ui.slider(0, 4, value=1, label="padded keys (item 1)", show_value=True)
    mo.hstack(
        [mh_heads, mh_bf, mh_kdim, mh_vdim, mh_bias, mh_zero, mh_avg, mh_pad],
        justify="start",
        gap=1,
        wrap=True,
    )
    return mh_avg, mh_bf, mh_bias, mh_heads, mh_kdim, mh_pad, mh_vdim, mh_zero


@app.cell
def _(
    Unavailable,
    gui,
    mh_avg,
    mh_bf,
    mh_bias,
    mh_heads,
    mh_kdim,
    mh_pad,
    mh_vdim,
    mh_zero,
    mo,
    topic,
    viz,
):
    _r = gui.run(
        topic.multihead_attention,
        num_heads=int(mh_heads.value),
        batch_first=mh_bf.value,
        kdim=mh_kdim.value,
        vdim=mh_vdim.value,
        add_bias_kv=mh_bias.value,
        add_zero_attn=mh_zero.value,
        average_attn_weights=mh_avg.value,
        padded_keys=mh_pad.value,
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.token_matrices(
                        {
                            ("average of heads" if mh_avg.value else f"head {_i}"): _w
                            for _i, _w in enumerate(_r["maps"])
                        },
                        _r["query_labels"],
                        _r["key_labels"],
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.multihead_attention,
        _out,
        note="Maps of batch item 1, whose last keys are padding (an empty column). Each head has its own projections and so its own pattern; `average_attn_weights=True` returns their mean only.",
    )


@app.cell
def _(mo):
    ts_norm = mo.ui.switch(value=False, label="norm_first (pre-LN)")
    ts_act = mo.ui.dropdown(["relu", "gelu", "silu (callable)"], value="relu", label="activation")
    ts_enc = mo.ui.slider(1, 4, value=2, label="encoder layers", show_value=True)
    ts_dec = mo.ui.slider(1, 4, value=2, label="decoder layers", show_value=True)
    mo.hstack([ts_norm, ts_act, ts_enc, ts_dec], justify="start", gap=2)
    return ts_act, ts_dec, ts_enc, ts_norm


@app.cell
def _(Unavailable, gui, mo, topic, ts_act, ts_dec, ts_enc, ts_norm, viz):
    _r = gui.run(
        topic.transformer_stack,
        norm_first=ts_norm.value,
        activation=ts_act.value,
        num_encoder_layers=ts_enc.value,
        num_decoder_layers=ts_dec.value,
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                mo.hstack(
                    [
                        mo.vstack(
                            [
                                mo.md("**TransformerEncoderLayer**"),
                                mo.mermaid(viz.nn.transformer_block_mermaid(ts_norm.value)),
                            ]
                        ),
                        mo.vstack(
                            [
                                mo.md("**TransformerDecoderLayer**"),
                                mo.mermaid(
                                    viz.nn.transformer_block_mermaid(ts_norm.value, decoder=True)
                                ),
                            ]
                        ),
                    ],
                    justify="start",
                    gap=3,
                ),
                gui.facts(_r["facts"]),
                gui.facts(
                    {
                        "encoder layer children": _r["layer"],
                        "decoder layer children": _r["decoder layer"],
                    }
                ),
            ]
        )
    )
    gui.demo(
        topic.transformer_stack,
        _out,
        note="Flip `norm_first` and compare the diagrams: the LayerNorm moves from the main path (after each `+`) onto the branches. The last two facts show the causal mask at work: editing the last target token changes only the last output.",
    )


@app.cell
def _(mo):
    nf_depth = mo.ui.slider(2, 24, value=12, label="layers", show_value=True)
    nf_depth
    return (nf_depth,)


@app.cell
def _(Unavailable, gui, nf_depth, topic, viz):
    _r = gui.run(topic.norm_first_depth, depth=nf_depth.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else gui.figure(
            viz.nn.curve_grid(
                _r["curves"],
                _r["layers"],
                columns=2,
                xlabel="layer",
                zero_lines=False,
                panel_size=(4.2, 2.8),
            )
        )
    )
    gui.demo(
        topic.norm_first_depth,
        _out,
        note="At initialization, one batch. Post-LN pins the residual stream at unit spread; pre-LN lets it grow layer after layer, which is why pre-LN stacks end with a LayerNorm.",
    )


@app.cell
def _(mo):
    fp_train = mo.ui.switch(value=False, label="training mode")
    fp_grad = mo.ui.switch(value=False, label="autograd on")
    fp_bf = mo.ui.switch(value=True, label="batch_first")
    fp_heads = mo.ui.dropdown(["2", "3", "4"], value="4", label="nhead")
    fp_norm = mo.ui.switch(value=False, label="norm_first")
    fp_act = mo.ui.dropdown(["relu", "gelu", "silu (callable)"], value="relu", label="activation")
    fp_hook = mo.ui.switch(value=False, label="forward hook")
    fp_pad = mo.ui.switch(value=True, label="padding mask")
    mo.hstack(
        [fp_train, fp_grad, fp_bf, fp_heads, fp_norm, fp_act, fp_hook, fp_pad],
        justify="start",
        gap=1,
        wrap=True,
    )
    return fp_act, fp_bf, fp_grad, fp_heads, fp_hook, fp_norm, fp_pad, fp_train


@app.cell
def _(
    Unavailable,
    fp_act,
    fp_bf,
    fp_grad,
    fp_heads,
    fp_hook,
    fp_norm,
    fp_pad,
    fp_train,
    gui,
    mo,
    topic,
):
    _r = gui.run(
        topic.fast_path,
        training_mode=fp_train.value,
        grad_enabled=fp_grad.value,
        batch_first=fp_bf.value,
        nhead=int(fp_heads.value),
        norm_first=fp_norm.value,
        activation=fp_act.value,
        hook=fp_hook.value,
        padding=fp_pad.value,
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.facts(_r["conditions"]),
                gui.facts(_r["facts"]),
                gui.facts({"attention / transformer ops that ran": _r["ops"]}),
            ]
        )
    )
    gui.demo(
        topic.fast_path,
        _out,
        note="Break any one condition and the fused op disappears from the list, while the values stay the same. `norm_first=True` keeps the fused layer op but turns off the nested-tensor packing (see the constructor warning).",
    )


@app.cell
def _(mo):
    pe_len = mo.ui.slider(8, 64, step=8, value=32, label="positions", show_value=True)
    pe_dim = mo.ui.slider(8, 64, step=8, value=32, label="d_model", show_value=True)
    mo.hstack([pe_len, pe_dim], justify="start", gap=2)
    return pe_dim, pe_len


@app.cell
def _(Unavailable, gui, mo, pe_dim, pe_len, topic, viz):
    _r = gui.run(topic.positional_encodings, length=pe_len.value, d_model=pe_dim.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.matrix_grid(
                        {
                            "sinusoidal table (row = position, column = feature)": _r["table"],
                            "cosine similarity between positions": _r["similarity"],
                        },
                        columns=2,
                        diverging=True,
                        annotate=False,
                        cell=0.12,
                        max_panel=4.2,
                        colorbar=True,
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.positional_encodings,
        _out,
        note="Left columns oscillate fast, right ones slowly, so every position gets a distinct code. On the right, nearby positions are similar and similarity fades with distance.",
    )


@app.cell
def _(gui, mo):
    tt_task = mo.ui.dropdown(["reverse", "marked"], value="reverse", label="task")
    tt_layers = mo.ui.slider(1, 3, value=1, label="layers", show_value=True)
    tt_heads = mo.ui.dropdown(["1", "2", "4"], value="2", label="heads")
    tt_pos = mo.ui.dropdown(["learned", "sinusoidal", "none"], value="learned", label="positions")
    tt_steps = mo.ui.slider(50, 600, step=50, value=200, label="steps", show_value=True)
    tt_log = mo.ui.switch(value=False, label="log to TensorBoard")
    # Training takes a few seconds, so it waits for the button.
    tt_button = gui.run_button("Train")
    mo.hstack(
        [tt_task, tt_layers, tt_heads, tt_pos, tt_steps, tt_log, tt_button],
        justify="start",
        gap=1,
        wrap=True,
    )
    return tt_button, tt_heads, tt_layers, tt_log, tt_pos, tt_steps, tt_task


@app.cell
def _(
    gui,
    mo,
    tb,
    topic,
    training,
    tt_button,
    tt_heads,
    tt_layers,
    tt_log,
    tt_pos,
    tt_steps,
    tt_task,
    viz,
):
    def _train():
        _writer = tb.make_writer(topic.TOPIC.id) if tt_log.value else None
        _result = {}
        _steps = topic.train_tiny_transformer(
            task=tt_task.value,
            layers=tt_layers.value,
            nhead=int(tt_heads.value),
            positional=tt_pos.value,
            steps=tt_steps.value,
            writer=_writer,
            result=_result,
        )

        def _render(records):
            _h = training.history(records)
            return gui.figure(
                viz.nn.curve_grid(
                    {"loss": {"loss": _h["loss"]}, "accuracy": {"accuracy": _h["accuracy"]}},
                    _h["step"],
                    columns=2,
                    xlabel="step",
                    zero_lines=False,
                    panel_size=(4.0, 2.6),
                )
            )

        _records = gui.live(_steps, _render, every=25, title="Training the transformer")
        if _writer is not None:
            _writer.close()
        _maps = {f"before · {_n}": _m for _n, _m in _result["before"].items()}
        _maps |= {f"after · {_n}": _m for _n, _m in _result["after"].items()}
        return mo.vstack(
            [
                _render(_records),
                gui.figure(
                    viz.nn.token_matrices(
                        _maps,
                        _result["tokens"],
                        _result["tokens"],
                        columns=len(_result["before"]),
                    )
                ),
                gui.facts(
                    {
                        _n: _v
                        for _n, _v in _result.items()
                        if _n not in ("before", "after", "tokens")
                    }
                ),
            ]
        )

    _out = _train() if tt_button.value else mo.md("*Press **Train** to run this demo.*")
    gui.demo(
        topic.train_tiny_transformer,
        _out,
        note="Top row of maps: attention before training; bottom row: after. Reversal ends as an anti-diagonal. `*` is the marker in the marked task: with two layers the second layer looks straight at the token after it. Try positions = none (reversal fails) or marked with one layer (fails).",
    )


@app.cell
def _(mo):
    sb_len = mo.ui.slider(16, 256, step=16, value=64, label="sequence length", show_value=True)
    sb_len
    return (sb_len,)


@app.cell
def _(Unavailable, gui, mo, sb_len, topic):
    _r = gui.run(topic.sdpa_backends, seq_len=sb_len.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack([gui.table(_r["backends"]), gui.facts(_r["facts"])])
    )
    gui.demo(
        topic.sdpa_backends,
        _out,
        note="The kernel names come from the profiler. On a GPU the table looks different: flash, memory-efficient and cuDNN attention then become available.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.flash_attention_registry,
        gui.facts(gui.run(topic.flash_attention_registry)),
        note="New in recent releases: a provider package registers its kernels under a name, and you opt in by name. Nothing here touches the real kernels.",
    )


@app.cell
def _(mo):
    cb_q = mo.ui.slider(1, 8, value=4, label="query_len", show_value=True)
    cb_k = mo.ui.slider(1, 10, value=7, label="key_len", show_value=True)
    mo.hstack([cb_q, cb_k], justify="start", gap=2)
    return cb_k, cb_q


@app.cell
def _(Unavailable, cb_k, cb_q, gui, mo, topic, viz):
    _r = gui.run(topic.causal_bias, query_len=cb_q.value, key_len=max(cb_k.value, cb_q.value))
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.token_matrices(
                        _r["maps"],
                        [f"q{_i}" for _i in range(cb_q.value)],
                        [f"k{_i}" for _i in range(max(cb_k.value, cb_q.value))],
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.causal_bias,
        _out,
        note="With as many queries as keys the two variants coincide. With fewer queries, upper-left leaves the last keys unseen, lower-right lets the last query see everything (key_len is raised to query_len if smaller).",
    )


@app.cell
def _(mo):
    fx_kind = mo.ui.dropdown(
        ["causal", "causal sliding window", "prefix-LM (causal or prefix)", "none (noop_mask)"],
        value="causal sliding window",
        label="mask_mod",
    )
    fx_len = mo.ui.slider(32, 256, step=32, value=64, label="length", show_value=True)
    fx_window = mo.ui.slider(1, 64, value=16, label="window / prefix", show_value=True)
    fx_block = mo.ui.dropdown(["8", "16", "32"], value="16", label="BLOCK_SIZE")
    fx_cap = mo.ui.slider(
        0.0, 5.0, step=0.5, value=0.0, label="soft-cap (0 = off)", show_value=True
    )
    mo.hstack([fx_kind, fx_len, fx_window, fx_block, fx_cap], justify="start", gap=1, wrap=True)
    return fx_block, fx_cap, fx_kind, fx_len, fx_window


@app.cell
def _(
    Unavailable,
    fx_block,
    fx_cap,
    fx_kind,
    fx_len,
    fx_window,
    gui,
    mo,
    topic,
    viz,
):
    _r = gui.run(
        topic.flex_attention_eager,
        kind=fx_kind.value,
        length=fx_len.value,
        window=fx_window.value,
        block_size=int(fx_block.value),
        softcap=fx_cap.value,
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [gui.figure(viz.nn.block_mask_view(_r["mask"], _r["blocks"])), gui.facts(_r["facts"])]
        )
    )
    gui.demo(
        topic.flex_attention_eager,
        _out,
        note="The mask is computed from the `mask_mod` function, and the BlockMask sorts the blocks: green ones need no masking, orange ones need `mask_mod` inside, blank ones are skipped. Smaller blocks skip more but cost more bookkeeping.",
    )


@app.cell
def _(gui):
    fc_button = gui.run_button("Compile and run")
    fc_button
    return (fc_button,)


@app.cell
def _(Unavailable, fc_button, gui, mo, topic):
    if fc_button.value:
        _r = gui.run(topic.flex_attention_compiled)
        _out = _r if isinstance(_r, Unavailable) else gui.facts(_r)
    else:
        _out = mo.md("*Press **Compile and run**: compilation takes several seconds.*")
    gui.demo(
        topic.flex_attention_compiled,
        _out,
        note="Sliding-window causal mask plus a per-head ALiBi bias, compiled into one kernel by inductor.",
    )


@app.cell
def _(Unavailable, gui, topic):
    _r = gui.run(topic.varlen_attention)
    gui.demo(
        topic.varlen_attention,
        _r if isinstance(_r, Unavailable) else gui.facts(_r),
        note="Three sequences of lengths 3, 7 and 2 packed into 12 rows; no padding anywhere.",
    )


if __name__ == "__main__":
    app.run()
