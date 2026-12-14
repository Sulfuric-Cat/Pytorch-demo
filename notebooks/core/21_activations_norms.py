import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/21 · Activations, normalization, dropout and linear layers",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t21_activations_norms as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    act_slope = mo.ui.slider(
        0.0, 0.5, step=0.05, value=0.1, label="LeakyReLU slope", show_value=True
    )
    act_alpha = mo.ui.slider(
        0.25, 3.0, step=0.25, value=1.0, label="ELU / CELU alpha", show_value=True
    )
    act_beta = mo.ui.slider(0.25, 5.0, step=0.25, value=1.0, label="Softplus beta", show_value=True)
    act_limit = mo.ui.slider(0.5, 4.0, step=0.5, value=1.0, label="Hardtanh range", show_value=True)
    act_lambd = mo.ui.slider(0.0, 2.0, step=0.25, value=0.5, label="shrink lambda", show_value=True)
    act_threshold = mo.ui.slider(-2.0, 2.0, step=0.5, value=1.0, label="Threshold", show_value=True)
    act_prelu = mo.ui.slider(-0.5, 1.0, step=0.05, value=0.25, label="PReLU init", show_value=True)
    act_gelu = mo.ui.dropdown(["none", "tanh"], value="none", label="GELU approximate")
    act_range = mo.ui.slider(2.0, 10.0, step=1.0, value=7.0, label="x range", show_value=True)
    mo.vstack(
        [
            mo.hstack([act_slope, act_prelu, act_threshold], justify="start", gap=2),
            mo.hstack([act_alpha, act_beta, act_gelu], justify="start", gap=2),
            mo.hstack([act_limit, act_lambd, act_range], justify="start", gap=2),
        ]
    )
    return (
        act_alpha,
        act_beta,
        act_gelu,
        act_lambd,
        act_limit,
        act_prelu,
        act_range,
        act_slope,
        act_threshold,
    )


@app.cell
def _(
    Unavailable,
    act_alpha,
    act_beta,
    act_gelu,
    act_lambd,
    act_limit,
    act_prelu,
    act_range,
    act_slope,
    act_threshold,
    gui,
    mo,
    topic,
    viz,
):
    _a = gui.run(
        topic.activation_gallery,
        negative_slope=act_slope.value,
        alpha=act_alpha.value,
        beta=act_beta.value,
        limit=act_limit.value,
        lambd=act_lambd.value,
        threshold=act_threshold.value,
        approximate=act_gelu.value,
        prelu_init=act_prelu.value,
        x_range=act_range.value,
    )
    _out = (
        _a
        if isinstance(_a, Unavailable)
        else mo.vstack(
            [
                mo.ui.tabs(
                    {
                        _family: gui.figure(
                            viz.nn.curve_grid(
                                _panels, _a["x"], columns=3, xlabel="x", panel_size=(2.6, 2.0)
                            )
                        )
                        for _family, _panels in _a["families"].items()
                    }
                ),
                mo.accordion(
                    {
                        "Summary of all 23 activations (computed on the plotted grid)": gui.table(
                            _a["summary"], page_size=25
                        )
                    }
                ),
            ]
        )
    )
    gui.demo(
        topic.activation_gallery,
        _out,
        note="Blue is the function, orange its derivative from autograd. One tab per family. The sliders set the parameters of the layers that have them; the list of layers is built by `_activation_table` in the module.",
    )


@app.cell
def _(mo):
    prelu_channels = mo.ui.slider(1, 8, value=3, label="PReLU channels", show_value=True)
    rrelu_seed = mo.ui.number(0, 99, value=0, label="seed (RReLU slopes)")
    mo.hstack([prelu_channels, rrelu_seed], justify="start", gap=2)
    return prelu_channels, rrelu_seed


@app.cell
def _(Unavailable, gui, mo, prelu_channels, rrelu_seed, topic):
    _p = gui.run(topic.parametric_and_inplace, channels=prelu_channels.value, seed=rrelu_seed.value)
    _out = (
        _p
        if isinstance(_p, Unavailable)
        else mo.vstack(
            [
                gui.facts({_n: _v for _n, _v in _p.items() if _n != "in-place functions"}),
                mo.md("**In-place functions on `[-2, -1, 0, 1, 2]`**"),
                gui.table([{"function": _n, **_v} for _n, _v in _p["in-place functions"].items()]),
            ]
        )
    )
    gui.demo(topic.parametric_and_inplace, _out)


@app.cell
def _(mo):
    temperature = mo.ui.slider(
        0.1, 5.0, step=0.1, value=1.0, label="temperature T", show_value=True
    )
    gumbel_seed = mo.ui.number(0, 99, value=0, label="seed (Gumbel noise)")
    mo.hstack([temperature, gumbel_seed], justify="start", gap=2)
    return gumbel_seed, temperature


@app.cell
def _(Unavailable, gui, gumbel_seed, mo, temperature, topic, viz):
    _s = gui.run(topic.softmax_family, temperature=temperature.value, seed=gumbel_seed.value)
    _out = (
        _s
        if isinstance(_s, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.grouped_bars(
                        {
                            f"logit {_l:g}": {_n: _d[_i] for _n, _d in _s["distributions"].items()}
                            for _i, _l in enumerate(_s["logits"])
                        },
                        ylabel="probability",
                        title=f"five logits at temperature {temperature.value:g}",
                    )
                ),
                gui.facts(_s["facts"]),
            ]
        )
    )
    gui.demo(
        topic.softmax_family,
        _out,
        note="Slide T toward 0.1 and the softmax becomes one-hot on the largest logit; toward 5 it approaches uniform. Change the seed to draw other Gumbel samples.",
    )


@app.cell
def _(mo):
    als_classes = mo.ui.slider(100, 20000, step=100, value=1000, label="classes", show_value=True)
    als_div = mo.ui.slider(1.0, 8.0, step=1.0, value=4.0, label="div_value", show_value=True)
    mo.hstack([als_classes, als_div], justify="start", gap=2)
    return als_classes, als_div


@app.cell
def _(als_classes, als_div, gui, topic):
    gui.demo(
        topic.adaptive_log_softmax,
        gui.facts(
            gui.run(topic.adaptive_log_softmax, classes=als_classes.value, div_value=als_div.value)
        ),
        note="Compare the two parameter counts as the number of classes grows.",
    )


@app.cell
def _(mo):
    na_batch = mo.ui.slider(2, 6, value=4, label="batch", show_value=True)
    na_groups = mo.ui.dropdown(
        {"1 (like LayerNorm)": 1, "2": 2, "3": 3, "6 (like InstanceNorm)": 6},
        value="2",
        label="GroupNorm groups (6 channels)",
    )
    mo.hstack([na_batch, na_groups], justify="start", gap=2)
    return na_batch, na_groups


@app.cell
def _(Unavailable, gui, mo, na_batch, na_groups, topic, viz):
    _n = gui.run(topic.norm_axes, batch=na_batch.value, groups=na_groups.value)
    _out = (
        _n
        if isinstance(_n, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.matrix_grid(
                        _n["maps"],
                        columns=3,
                        annotate=False,
                        cmap="Blues",
                        cell=0.45,
                        xlabel="channel",
                        ylabel="batch sample",
                    )
                ),
                gui.table(_n["rows"]),
            ]
        )
    )
    gui.demo(
        topic.norm_axes,
        _out,
        note="Each panel is a batch × channels grid (the length dimension is collapsed). Dark cells are the inputs that one output, at sample 1 and channel 2, depends on. BatchNorm is the only layer whose group crosses samples, which is why it alone behaves differently in eval mode and breaks with tiny batches.",
    )


@app.cell
def _(mo):
    bn_momentum = mo.ui.slider(0.01, 1.0, step=0.01, value=0.1, label="momentum", show_value=True)
    bn_batch = mo.ui.slider(1, 128, value=32, label="batch size", show_value=True)
    bn_batches = mo.ui.slider(5, 200, step=5, value=40, label="batches", show_value=True)
    mo.hstack([bn_momentum, bn_batch, bn_batches], justify="start", gap=2)
    return bn_batch, bn_batches, bn_momentum


@app.cell
def _(Unavailable, bn_batch, bn_batches, bn_momentum, gui, mo, topic, viz):
    _b = gui.run(
        topic.batchnorm_train_eval,
        momentum=bn_momentum.value,
        batches=bn_batches.value,
        batch_size=bn_batch.value,
    )
    _out = (
        _b
        if isinstance(_b, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.line_chart(
                        {
                            "running_mean (target 3)": _b["running_mean"],
                            "running_var (target 4)": _b["running_var"],
                            "std of eval-mode output (target 1)": _b["eval output std"],
                        },
                        x=range(len(_b["running_mean"])),
                        xlabel="training batches seen",
                        title="what BatchNorm has learned about data from N(3, 2²)",
                    )
                ),
                gui.facts(_b["facts"]),
            ]
        )
    )
    gui.demo(
        topic.batchnorm_train_eval,
        _out,
        note="Small momentum: slow but smooth estimates. Momentum 1: the estimates are just the last batch. Small batches make every curve noisy. With batch size 1 no update is possible at all (see the ValueError in the facts).",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.norm_family, gui.table(gui.run(topic.norm_family), page_size=25))


@app.cell
def _(mo):
    drop_p = mo.ui.slider(0.0, 0.9, step=0.1, value=0.5, label="p", show_value=True)
    drop_seed = mo.ui.number(0, 99, value=0, label="seed")
    mo.hstack([drop_p, drop_seed], justify="start", gap=2)
    return drop_p, drop_seed


@app.cell
def _(Unavailable, drop_p, drop_seed, gui, mo, topic, viz):
    _d = gui.run(topic.dropout_masks, p=drop_p.value, seed=drop_seed.value)
    _out = (
        _d
        if isinstance(_d, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.matrix_grid(
                        _d["masks"], columns=2, diverging=True, cell=0.42, max_panel=3.9
                    )
                ),
                gui.facts(_d["facts"]),
                gui.facts(_d["functional forms keep the shape"]),
            ]
        )
    )
    gui.demo(
        topic.dropout_masks,
        _out,
        note="The input is all ones, so each cell shows what the layer did to it: 0 means dropped, and survivors are scaled up. The alpha variants replace dropped units by a negative value instead of zero.",
    )


@app.cell
def _(mo):
    lin_in = mo.ui.slider(1, 8, value=4, label="in_features", show_value=True)
    lin_out = mo.ui.slider(1, 8, value=3, label="out_features", show_value=True)
    mo.hstack([lin_in, lin_out], justify="start", gap=2)
    return lin_in, lin_out


@app.cell
def _(gui, lin_in, lin_out, topic):
    gui.demo(
        topic.linear_layers,
        gui.facts(
            gui.run(topic.linear_layers, in_features=lin_in.value, out_features=lin_out.value)
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.low_precision_matmul,
        gui.facts(gui.run(topic.low_precision_matmul)),
        note="Each entry was tried on this machine. Entries that say *not available here* quote PyTorch's own error: those kernels exist for CUDA only.",
    )


if __name__ == "__main__":
    app.run()
