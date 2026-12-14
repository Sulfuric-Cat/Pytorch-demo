"""core/19 · Module anatomy, containers and hooks.

`nn.Module` is the one class every model, layer and loss is built from. It does
bookkeeping: it remembers which tensors are learnable, which are state, which
modules are nested inside, and it lets you observe or change any call through
hooks. Knowing exactly what it tracks explains why optimizers, checkpoints,
`.to(device)` and `eval()` all "just work", and why they silently do not when a
tensor or a layer is stored the wrong way.

Docs: https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html
      https://docs.pytorch.org/docs/2.15/nn.html#containers
      https://docs.pytorch.org/docs/2.15/notes/modules.html
"""

from __future__ import annotations

import warnings
from collections import OrderedDict
from typing import Any

import torch
from torch import nn
from torch.nn.modules import module as module_hooks
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
from torch.utils.module_tracker import ModuleTracker

from torch_tour.env import pick_device
from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/19",
    title="Module anatomy, containers and hooks",
    summary=(
        "What an nn.Module tracks (parameters, buffers, submodules, modes), how "
        "state dicts and conversions work, the container classes, lazy modules, "
        "and hooks that expose activations and gradients of every layer."
    ),
    apis=(
        Api("torch.nn.Module"),
        Api("torch.nn.Parameter"),
        Api("torch.nn.Buffer"),
        Api("torch.nn.UninitializedParameter"),
        Api("torch.nn.UninitializedBuffer"),
        Api("torch.nn.parameter.is_lazy"),
        Api("torch.nn.Module.register_buffer"),
        Api("torch.nn.Module.register_parameter"),
        Api("torch.nn.Module.parameters"),
        Api("torch.nn.Module.buffers"),
        Api("torch.nn.Module.named_parameters"),
        Api("torch.nn.Module.named_buffers"),
        Api("torch.nn.Module.named_modules"),
        Api("torch.nn.Module.named_children"),
        Api("torch.nn.Module.children"),
        Api("torch.nn.Module.modules"),
        Api("torch.nn.Module.add_module"),
        Api("torch.nn.Module.register_module"),
        Api("torch.nn.Module.get_submodule"),
        Api("torch.nn.Module.set_submodule"),
        Api("torch.nn.Module.get_parameter"),
        Api("torch.nn.Module.get_buffer"),
        Api("torch.nn.Module.extra_repr"),
        Api("torch.nn.Module.forward"),
        Api("torch.nn.Module.state_dict"),
        Api("torch.nn.Module.load_state_dict"),
        Api("torch.nn.Module.get_extra_state"),
        Api("torch.nn.Module.set_extra_state"),
        Api("torch.nn.Module.register_state_dict_pre_hook"),
        Api("torch.nn.Module.register_state_dict_post_hook"),
        Api("torch.nn.Module.register_load_state_dict_pre_hook"),
        Api("torch.nn.Module.register_load_state_dict_post_hook"),
        Api("torch.nn.modules.utils.consume_prefix_in_state_dict_if_present"),
        Api("torch.nn.Module.train"),
        Api("torch.nn.Module.eval"),
        Api("torch.nn.Module.requires_grad_"),
        Api("torch.nn.Module.zero_grad"),
        Api("torch.nn.Module.apply"),
        Api("torch.nn.Module.to"),
        Api("torch.nn.Module.cpu"),
        Api("torch.nn.Module.type"),
        Api("torch.nn.Module.float"),
        Api("torch.nn.Module.double"),
        Api("torch.nn.Module.half"),
        Api("torch.nn.Module.bfloat16"),
        Api("torch.nn.Module.to_empty"),
        Api("torch.nn.Module.share_memory"),
        Api("torch.__future__.set_overwrite_module_params_on_conversion"),
        Api("torch.__future__.get_overwrite_module_params_on_conversion"),
        Api("torch.__future__.set_swap_module_params_on_conversion"),
        Api("torch.__future__.get_swap_module_params_on_conversion"),
        Api("torch.nn.Sequential"),
        Api("torch.nn.ModuleList"),
        Api("torch.nn.ModuleDict"),
        Api("torch.nn.ParameterList"),
        Api("torch.nn.ParameterDict"),
        Api("torch.nn.Module.register_forward_pre_hook"),
        Api("torch.nn.Module.register_forward_hook"),
        Api("torch.nn.Module.register_full_backward_hook"),
        Api("torch.nn.Module.register_full_backward_pre_hook"),
        Api("torch.nn.modules.module.register_module_forward_pre_hook"),
        Api("torch.nn.modules.module.register_module_forward_hook"),
        Api("torch.nn.modules.module.register_module_full_backward_pre_hook"),
        Api("torch.nn.modules.module.register_module_full_backward_hook"),
        Api("torch.nn.modules.module.register_module_parameter_registration_hook"),
        Api("torch.nn.modules.module.register_module_buffer_registration_hook"),
        Api("torch.nn.modules.module.register_module_module_registration_hook"),
        Api("torch.nn.modules.lazy.LazyModuleMixin"),
        Api("torch.nn.LazyLinear"),
        Api("torch.nn.LazyConv2d"),
        Api("torch.nn.LazyBatchNorm1d"),
        Api("torch.utils.module_tracker.ModuleTracker"),
        Api("torch.nn.modules.linear.Linear"),
        Api("torch.nn.modules.conv.Conv2d"),
        Api("torch.nn.modules.container.Sequential"),
        Api("torch.nn.modules.module.Module"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/nn.html",
        "https://docs.pytorch.org/docs/2.15/notes/modules.html",
        "https://docs.pytorch.org/docs/2.15/module_tracker.html",
        "https://docs.pytorch.org/docs/2.15/future_mod.html",
    ),
)


class Scaler(nn.Module):
    """A tiny layer that holds one of every kind of tensor a module can own."""

    def __init__(self, features: int = 3) -> None:
        super().__init__()
        # Learnable: assigning an nn.Parameter registers it automatically.
        self.weight = nn.Parameter(torch.ones(features))
        # The explicit spelling of the same thing; also the way to register "no bias".
        self.register_parameter("bias", nn.Parameter(torch.zeros(features)))
        # State that is saved and moved but not trained (like BatchNorm's running mean).
        self.register_buffer("running_mean", torch.zeros(features))
        # nn.Buffer is the attribute-style spelling of register_buffer. The wrapper
        # is only a marker: what ends up stored is a plain tensor.
        self.steps = nn.Buffer(torch.tensor(0))
        # Non-persistent: moved with the module, but left out of the state dict.
        # Right for caches that can be rebuilt, such as a positional table.
        self.register_buffer("cache", torch.arange(features).float(), persistent=False)
        # A plain tensor attribute: the module does not know it exists.
        self.forgotten = torch.full((features,), 7.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.running_mean) * self.weight + self.bias

    def extra_repr(self) -> str:
        # Shown inside the parentheses of repr(module); keep it to the constructor arguments.
        return f"features={self.weight.numel()}"


class Block(nn.Module):
    """Linear + activation, used to build nested models for the traversal demos."""

    def __init__(self, n_in: int, n_out: int) -> None:
        super().__init__()
        self.linear = nn.Linear(n_in, n_out)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.linear(x))


class Net(nn.Module):
    """A small nested model: two blocks, a normalization layer and a head."""

    def __init__(self, n_in: int = 4, hidden: int = 8, n_out: int = 2) -> None:
        super().__init__()
        self.body = nn.Sequential(Block(n_in, hidden), Block(hidden, hidden))
        self.norm = nn.BatchNorm1d(hidden)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(self.body(x)))


@demo("Parameters, buffers and plain attributes")
def parameters_and_buffers(features: int = 3) -> list[dict[str, Any]]:
    """Where each kind of tensor shows up: optimizer, state dict, dtype conversion.

    The row to remember is the last one. A tensor stored as a plain attribute is
    invisible to the module, so it is not trained, not saved and not moved, and
    the first sign is a device mismatch error on a GPU machine.
    """
    m = Scaler(features)
    params = dict(m.named_parameters())
    buffers = dict(m.named_buffers())
    saved = m.state_dict()
    # A dtype conversion stands in for a device move: both go through the same
    # code path (Module._apply), and this one can be observed on a CPU-only machine.
    m.double()
    rows = []
    for name in ("weight", "bias", "running_mean", "steps", "cache", "forgotten"):
        t = getattr(m, name)
        rows.append(
            {
                "attribute": name,
                "type": type(t).__name__,
                "in parameters()": name in params,
                "in buffers()": name in buffers,
                "in state_dict()": name in saved,
                "requires_grad": t.requires_grad,
                # Integer buffers keep their dtype: .double() only casts floating point.
                "dtype after .double()": str(t.dtype).removeprefix("torch."),
            }
        )
    return rows


@demo("Walking a module tree")
def module_traversal(hidden: int = 8) -> dict[str, Any]:
    """Every way to list or reach what is inside a model."""
    model = Net(hidden=hidden)
    out: dict[str, Any] = {
        # children: direct submodules only. modules: the whole tree, self included.
        "named_children()": [name for name, _ in model.named_children()],
        "len(list(children()))": len(list(model.children())),
        "named_modules()": [name or "(root)" for name, _ in model.named_modules()],
        "len(list(modules()))": len(list(model.modules())),
        "named_parameters()": {n: tuple(p.shape) for n, p in model.named_parameters()},
        "named_buffers()": {n: tuple(b.shape) for n, b in model.named_buffers()},
        # recurse=False restricts the listing to tensors owned by this module itself.
        "named_parameters(recurse=False)": [n for n, _ in model.named_parameters(recurse=False)],
        "parameter count": sum(p.numel() for p in model.parameters()),
        "buffer count": sum(b.numel() for b in model.buffers()),
    }
    # Dotted paths are the same strings the state dict uses as keys.
    out["get_submodule('body.1.linear')"] = repr(model.get_submodule("body.1.linear"))
    out["get_parameter('head.bias').shape"] = tuple(model.get_parameter("head.bias").shape)
    out["get_buffer('norm.running_var').shape"] = tuple(model.get_buffer("norm.running_var").shape)

    # Replacing a layer by path: the usual way to swap the head of a pretrained model.
    model.set_submodule("head", nn.Linear(hidden, 5))
    out["after set_submodule('head', Linear(hidden, 5))"] = repr(model.head)
    # add_module and register_module are the same call; plain attribute assignment
    # does the same too. They exist for names that are not valid identifiers.
    model.add_module("extra", nn.Identity())
    model.register_module("drop", nn.Dropout(0.1))
    out["children after add_module / register_module"] = [n for n, _ in model.named_children()]
    # repr() nests the children's repr and each module's extra_repr().
    out["repr(Scaler(3))"] = repr(Scaler(3))
    return out


@demo("A module tree with parameter counts")
def module_tree(hidden: int = 8, blocks: int = 2) -> list[dict[str, Any]]:
    """One row per module: its path, its parent, and how many parameters it holds.

    The rows are what `viz.nn.module_tree_mermaid` draws. Counting parameters per
    subtree is the quickest way to see where a model's size comes from.
    """
    body = nn.Sequential(*[Block(4 if i == 0 else hidden, hidden) for i in range(blocks)])
    model = nn.Sequential(
        OrderedDict(body=body, norm=nn.BatchNorm1d(hidden), head=nn.Linear(hidden, 2))
    )
    rows = []
    for path, module in model.named_modules():
        own = sum(p.numel() for p in module.parameters(recurse=False))
        rows.append(
            {
                "path": path or "(root)",
                # The parent path is everything before the last dot; top-level
                # modules hang off the root.
                "parent": (path.rpartition(".")[0] or "(root)") if path else "",
                "type": type(module).__name__,
                "own parameters": own,
                "parameters in subtree": sum(p.numel() for p in module.parameters()),
                "buffers": sum(b.numel() for b in module.buffers(recurse=False)),
            }
        )
    return rows


class Counter(nn.Module):
    """A module with state that is not a tensor, saved through the extra-state hooks."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.linear(x)

    def get_extra_state(self) -> Any:
        # Whatever is returned here is stored in the state dict under "_extra_state".
        return {"calls": self.calls}

    def set_extra_state(self, state: Any) -> None:
        self.calls = state["calls"]


@demo("state_dict and load_state_dict")
def state_dict_roundtrip(strict: bool = False, assign: bool = False) -> dict[str, Any]:
    """Save and restore a model, with a deliberately mismatched checkpoint.

    The checkpoint has no `head.bias` and has a stray key. `strict=False` loads
    what matches and reports the rest, which is how a pretrained body is loaded
    into a model with a new head. `strict=True` raises, but only at the end: the
    matching tensors have been copied by then, so a caught error leaves the
    model half loaded.
    """
    g = torch.Generator().manual_seed(0)
    source, target = Net(), Net()
    with torch.no_grad():
        for p in source.parameters():
            p.copy_(torch.randn(p.shape, generator=g))
    state = source.state_dict()
    out: dict[str, Any] = {
        "type(state_dict)": type(state).__name__,
        "keys": list(state),
        # The state dict holds references, not copies: clone it (or save it to
        # disk) before training on, or the "checkpoint" follows the live weights.
        "state_dict shares memory with the model": (
            state["head.weight"].data_ptr() == source.head.weight.data_ptr()
        ),
    }

    # Checkpoints saved from a DataParallel / DDP wrapper carry a "module." prefix.
    wrapped = OrderedDict((f"module.{k}", v) for k, v in state.items())
    consume_prefix_in_state_dict_if_present(wrapped, "module.")
    out["keys equal after consume_prefix"] = list(wrapped) == list(state)

    broken = OrderedDict(state)
    del broken["head.bias"]
    broken["stray.weight"] = torch.zeros(1)
    try:
        result = target.load_state_dict(broken, strict=strict, assign=assign)
        out["missing_keys"] = result.missing_keys
        out["unexpected_keys"] = result.unexpected_keys
    except RuntimeError as err:
        # The error names every mismatch. It is raised after the copy loop.
        out["error"] = str(err).splitlines()[0]
        out["error lists"] = [line.strip() for line in str(err).splitlines()[1:]]
    out["weights equal after load"] = bool(torch.equal(target.head.weight, source.head.weight))
    # assign=False copies values into the existing parameters, so optimizers that
    # hold those parameters keep working. assign=True puts the checkpoint's
    # tensors into the module instead: no copy, and the checkpoint's dtype and
    # device win, but the model now aliases the checkpoint.
    out["parameter aliases the checkpoint tensor"] = (
        target.head.weight.data_ptr() == broken["head.weight"].data_ptr()
    )

    # Non-tensor state travels through get_extra_state / set_extra_state.
    counter = Counter()
    counter(torch.zeros(1, 2))
    counter(torch.zeros(1, 2))
    fresh = Counter()
    fresh.load_state_dict(counter.state_dict())
    out["Counter state_dict keys"] = list(counter.state_dict())
    out["calls restored through set_extra_state"] = fresh.calls
    return out


@demo("State-dict hooks")
def state_dict_hooks() -> dict[str, Any]:
    """Hooks that run when a state dict is produced or loaded.

    They are how libraries keep old checkpoints loadable after renaming a layer:
    a load pre-hook rewrites the incoming keys before the strict check runs.
    """
    events: list[str] = []
    model = nn.Linear(2, 1)

    def before_save(module: nn.Module, prefix: str, keep_vars: bool) -> None:
        events.append("state_dict pre-hook")

    def after_save(module: nn.Module, state: dict, prefix: str, local_metadata: dict) -> None:
        # The post-hook may edit the dict in place; here it adds a version tag.
        events.append("state_dict post-hook")
        state[prefix + "format_version"] = torch.tensor(2)

    def before_load(module, state, prefix, local_metadata, strict, missing, unexpected, errors):
        events.append("load pre-hook")
        # Accept checkpoints from before a rename: "w" is the old name of "weight".
        if prefix + "w" in state:
            state[prefix + "weight"] = state.pop(prefix + "w")
        state.pop(prefix + "format_version", None)

    def after_load(module: nn.Module, incompatible: Any) -> None:
        events.append(f"load post-hook (missing={incompatible.missing_keys})")

    handles = [
        model.register_state_dict_pre_hook(before_save),
        model.register_state_dict_post_hook(after_save),
        model.register_load_state_dict_pre_hook(before_load),
        model.register_load_state_dict_post_hook(after_load),
    ]
    saved = model.state_dict()
    old_style = {"w": torch.full((1, 2), 3.0), "bias": torch.zeros(1)}
    model.load_state_dict(old_style)
    # Every register_* call returns a handle; removing it restores normal behaviour.
    for handle in handles:
        handle.remove()
    return {
        "keys produced with the post-hook": list(saved),
        "events": events,
        "weight after loading the old-style checkpoint": model.weight.detach().clone(),
        "keys after removing the hooks": list(model.state_dict()),
    }


@demo("train, eval, requires_grad_ and zero_grad")
def modes_and_grad(p_drop: float = 0.5, seed: int = 0) -> dict[str, Any]:
    """The switches a training loop flips, and what each one really changes.

    `eval()` and `no_grad()` are independent: the first changes layer behaviour
    (dropout, batch norm), the second stops gradient tracking. Validation code
    needs both, and forgetting `train()` afterwards is a classic silent bug.
    """
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(4, 4), nn.Dropout(p_drop), nn.Linear(4, 1))
    x = torch.ones(1, 4)
    out: dict[str, Any] = {"training flag after construction": model.training}
    # Two calls in training mode differ, because dropout draws a new mask each time.
    out["train(): two calls give the same output"] = bool(torch.equal(model(x), model(x)))
    model.eval()
    # eval() is train(False); it sets the flag on every submodule.
    out["after eval(): flags"] = [m.training for m in model.modules()]
    out["eval(): two calls give the same output"] = bool(torch.equal(model(x), model(x)))
    # eval() does not stop autograd: the output still carries a graph.
    out["eval(): output.requires_grad"] = model(x).requires_grad
    model.train()

    # Freezing: requires_grad_(False) on a submodule removes it from training.
    model[0].requires_grad_(False)
    out["requires_grad per parameter"] = {n: p.requires_grad for n, p in model.named_parameters()}
    model(x).sum().backward()
    out["grad is None for frozen layer"] = model[0].weight.grad is None
    out["grad exists for trained layer"] = model[2].weight.grad is not None
    # zero_grad sets gradients to None by default (set_to_none=True), which frees
    # the memory and lets optimizers skip parameters that got no gradient.
    model.zero_grad()
    out["after zero_grad(): grad"] = model[2].weight.grad
    model(x).sum().backward()
    model.zero_grad(set_to_none=False)
    out["after zero_grad(set_to_none=False): grad sum"] = float(model[2].weight.grad.sum())
    return out


@demo("Conversions: to, float, double, half and the torch.__future__ flags")
def conversions(device: str = "auto") -> dict[str, Any]:
    """Move and cast a module, and see whether its Parameter objects survive.

    An optimizer keeps references to the Parameter objects it was given. By
    default a conversion changes them in place, so the references stay valid.
    The `torch.__future__` flags change that mechanism.
    """
    target = pick_device(device)
    model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
    weight = model[0].weight
    out: dict[str, Any] = {"device picked": str(target)}

    # Module.to changes the module in place and returns it (unlike Tensor.to,
    # which returns a new tensor and leaves the original alone).
    out["model.to(...) returns the same module"] = model.to(target) is model
    out["weight device after to(device)"] = str(model[0].weight.device)
    model.cpu()
    casts = {}
    for name in ("double", "half", "bfloat16", "float"):
        getattr(model, name)()
        casts[f".{name}()"] = str(model[0].weight.dtype).removeprefix("torch.")
    out["dtype casts"] = casts
    # Casts skip integer buffers: BatchNorm's batch counter stays int64.
    out["num_batches_tracked dtype after the casts"] = str(model[1].num_batches_tracked.dtype)
    out[".to(torch.float64) casts too"] = str(model.to(torch.float64)[0].weight.dtype)
    # Module.type takes a type or its name, an older spelling of the same cast.
    out[".type(torch.float32)"] = str(model.type(torch.float32)[0].weight.dtype)
    out["default: same Parameter object after all conversions"] = model[0].weight is weight

    saved = (
        torch.__future__.get_overwrite_module_params_on_conversion(),
        torch.__future__.get_swap_module_params_on_conversion(),
    )
    try:
        # overwrite: build new Parameter objects. Anything that kept the old
        # ones (an optimizer created earlier) is now training stale tensors.
        torch.__future__.set_overwrite_module_params_on_conversion(True)
        before = model[0].weight
        model.double()
        out["overwrite flag: same Parameter object"] = model[0].weight is before
        out["overwrite flag: old object keeps old dtype"] = str(before.dtype)
        torch.__future__.set_overwrite_module_params_on_conversion(False)

        # swap: exchange the contents of the old and new tensor objects with
        # torch.utils.swap_tensors, so the identity is kept and no `.data`
        # assignment is involved. It takes precedence over the overwrite flag.
        torch.__future__.set_swap_module_params_on_conversion(True)
        before = model[0].weight
        model.float()
        out["swap flag: same Parameter object"] = model[0].weight is before
        out["swap flag: dtype"] = str(before.dtype)
    finally:
        # Process-wide flags: always put them back.
        torch.__future__.set_overwrite_module_params_on_conversion(saved[0])
        torch.__future__.set_swap_module_params_on_conversion(saved[1])

    # to_empty moves the structure without copying values. It is the only way
    # off the meta device, whose tensors have no data to copy.
    skeleton = nn.Linear(3, 3, device="meta")
    out["meta module -> to_empty(device='cpu')"] = str(
        skeleton.to_empty(device="cpu").weight.device
    )
    # share_memory moves every tensor to shared memory for multiprocessing.
    out["share_memory(): weight.is_shared()"] = nn.Linear(2, 2).share_memory().weight.is_shared()
    return out


@demo("apply: run a function on every submodule")
def apply_init(seed: int = 0) -> dict[str, Any]:
    """Custom initialization with `Module.apply`, which visits children before parents."""
    torch.manual_seed(seed)
    model = Net()
    visited: list[str] = []

    def init(module: nn.Module) -> None:
        visited.append(type(module).__name__)
        # Dispatch on the layer type: each kind of layer wants its own scheme.
        if isinstance(module, nn.Linear):
            nn.init.constant_(module.weight, 0.5)
            nn.init.zeros_(module.bias)

    returned = model.apply(init)
    return {
        "visit order (children first, root last)": visited,
        "apply returns the module": returned is model,
        "all Linear weights are 0.5": all(
            bool((m.weight == 0.5).all()) for m in model.modules() if isinstance(m, nn.Linear)
        ),
        "BatchNorm weight untouched": bool((model.norm.weight == 1).all()),
    }


@demo("Containers: Sequential, ModuleList, ModuleDict, ParameterList, ParameterDict")
def containers(layers: int = 3) -> list[dict[str, Any]]:
    """Why layers must live in a container and not in a Python list or dict.

    A plain list hides its layers from the parent module: they are not trained,
    not saved and not moved to the GPU, and nothing warns about it.
    """

    class Holder(nn.Module):
        def __init__(self, held: Any) -> None:
            super().__init__()
            self.held = held

    def row(label: str, held: Any, note: str) -> dict[str, Any]:
        holder = Holder(held)
        return {
            "stored as": label,
            "len": len(held),
            "parameters the parent sees": sum(p.numel() for p in holder.parameters()),
            "state_dict keys": len(holder.state_dict()),
            "note": note,
        }

    make = lambda: [nn.Linear(2, 2) for _ in range(layers)]  # noqa: E731
    seq = nn.Sequential(*make())
    # Sequential is the only container with a forward(): it chains its children.
    # It also supports list-style editing and slicing (a slice is a new Sequential).
    seq.append(nn.ReLU())
    seq.insert(1, nn.Tanh())
    seq.extend([nn.Linear(2, 2)])
    named = nn.Sequential(OrderedDict(first=nn.Linear(2, 2), act=nn.ReLU()))

    mlist = nn.ModuleList(make())
    mlist.append(nn.Linear(2, 2))
    mdict = nn.ModuleDict({"encoder": nn.Linear(2, 2), "decoder": nn.Linear(2, 2)})
    mdict.update({"extra": nn.Linear(2, 2)})
    plist = nn.ParameterList([nn.Parameter(torch.zeros(2)) for _ in range(layers)])
    # Plain tensors put into a ParameterDict or ParameterList become Parameters.
    pdict = nn.ParameterDict({"scale": torch.ones(3), "shift": nn.Parameter(torch.zeros(3))})

    return [
        row("python list", make(), "invisible to the parent: nothing is registered"),
        row("nn.ModuleList", mlist, "a list that registers; you write the loop in forward()"),
        row("nn.ModuleDict", mdict, f"keys {list(mdict.keys())}; choose a branch by name"),
        row(
            "nn.Sequential",
            seq,
            f"callable: output shape {tuple(seq(torch.zeros(5, 2)).shape)}; "
            f"seq[:2] is a {type(seq[:2]).__name__}",
        ),
        row(
            "nn.Sequential(OrderedDict)",
            named,
            f"children named {[n for n, _ in named.named_children()]}",
        ),
        row("nn.ParameterList", plist, "a list of parameters, e.g. one scale per layer"),
        row(
            "nn.ParameterDict",
            pdict,
            f"plain tensor became {type(pdict['scale']).__name__}",
        ),
    ]


@demo("Forward hooks: observe or change a call without editing the model")
def forward_hooks(scale: float = 0.0, seed: int = 0) -> dict[str, Any]:
    """Pre-hooks see and may replace the inputs; forward hooks the output.

    Hooks are how activations are captured for debugging, feature extraction
    and visualisation. They run only when the module is *called* (`layer(x)`),
    not when `layer.forward(x)` is invoked directly.
    """
    g = torch.Generator().manual_seed(seed)
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    with torch.no_grad():
        # A large negative bias makes the raw output negative for any input, so
        # the effect of the clamping hook below cannot be missed.
        model[2].bias.fill_(-10.0)
    x = torch.randn(2, 3, generator=g)
    log: list[str] = []
    captured: dict[str, torch.Tensor] = {}

    def pre(module: nn.Module, args: tuple) -> tuple | None:
        log.append(f"pre-hook: input shape {tuple(args[0].shape)}")
        # Returning a tuple replaces the positional inputs; None keeps them.
        return (args[0] * scale,) if scale else None

    def capture(module: nn.Module, args: tuple, output: torch.Tensor) -> None:
        # Detach: keeping the graph alive would hold every intermediate in memory.
        captured["relu"] = output.detach()

    def with_kwargs(module, args, kwargs, output):
        log.append(f"with_kwargs hook: kwargs {sorted(kwargs)}")
        # A forward hook that returns a value replaces the module's output.
        return output.clamp(min=0)

    def always(module: nn.Module, args: tuple, output: Any) -> None:
        log.append(f"always_call hook ran, output is {type(output).__name__}")

    handles = [
        model[0].register_forward_pre_hook(pre),
        model[1].register_forward_hook(capture),
        model[2].register_forward_hook(with_kwargs, with_kwargs=True),
    ]
    hooked = model(x)
    # Calling .forward() directly bypasses __call__, and with it this module's
    # hooks: the unclamped (negative) output comes back.
    direct = model[2].forward(captured["relu"])
    for handle in handles:
        handle.remove()

    class Fails(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise ValueError("forward failed")

    failing = Fails()
    # always_call=True runs the hook even when forward raises: the place for
    # cleanup such as stopping a timer or releasing a resource.
    handle = failing.register_forward_hook(always, always_call=True)
    try:
        failing(x)
    except ValueError as err:
        log.append(f"caller still sees the error: {err}")
    handle.remove()

    return {
        "log": log,
        "captured ReLU output shape": tuple(captured["relu"].shape),
        # Changes with `scale`: the pre-hook rescaled what the first layer received.
        "captured ReLU output mean": float(captured["relu"].mean()),
        "layer.forward(h) skips the hook: output is negative": bool((direct < 0).all()),
        "model(x): output was clamped by the hook": bool((hooked >= 0).all()),
        "hooks left after remove()": len(model[0]._forward_pre_hooks)
        + len(model[1]._forward_hooks)
        + len(model[2]._forward_hooks),
    }


@demo("Capture activations and gradients of every layer")
def activation_and_gradient_capture(
    depth: int = 8, width: int = 64, activation: str = "tanh", gain: float = 1.0, seed: int = 0
) -> dict[str, Any]:
    """Statistics per layer of a deep MLP, collected with forward and backward hooks.

    This is the standard diagnostic for vanishing or exploding signals: the
    activation spread should stay roughly constant with depth, and so should the
    gradient norm on the way back. Lower `gain` and both collapse toward zero.
    """
    acts = {"tanh": nn.Tanh, "relu": nn.ReLU, "sigmoid": nn.Sigmoid, "identity": nn.Identity}
    g = torch.Generator().manual_seed(seed)
    layers: list[nn.Module] = []
    for _ in range(depth):
        linear = nn.Linear(width, width)
        with torch.no_grad():
            # Standard deviation gain / sqrt(fan_in): gain 1 keeps the variance
            # of a linear layer's output equal to that of its input.
            linear.weight.copy_(torch.randn(width, width, generator=g) * gain / width**0.5)
            linear.bias.zero_()
        layers += [linear, acts[activation]()]
    head = nn.Linear(width, 1)
    with torch.no_grad():
        # Drawn from the same generator, so the whole demo depends on `seed` only.
        head.weight.copy_(torch.randn(1, width, generator=g) / width**0.5)
        head.bias.zero_()
    model = nn.Sequential(*layers, head)

    stats: dict[str, dict[str, float]] = {}
    handles = []

    def forward_hook(name: str):
        def hook(module: nn.Module, args: tuple, output: torch.Tensor) -> None:
            # Detach before reducing: the hook must not extend the autograd graph.
            output = output.detach()
            stats.setdefault(name, {})["activation std"] = float(output.std())
            stats[name]["activation mean"] = float(output.mean())

        return hook

    def backward_hook(name: str):
        def hook(module: nn.Module, grad_input: tuple, grad_output: tuple) -> None:
            # grad_output is the gradient of the loss w.r.t. this module's output.
            stats.setdefault(name, {})["gradient norm"] = float(grad_output[0].norm())

        return hook

    def backward_pre_hook(name: str):
        def hook(module: nn.Module, grad_output: tuple) -> None:
            # Runs before the module's backward; may return replacement gradients
            # (gradient clipping per layer is done this way). Here it only looks.
            stats.setdefault(name, {})["gradient max"] = float(grad_output[0].abs().max())

        return hook

    for index, module in enumerate(model):
        if isinstance(module, tuple(acts.values())):
            name = f"layer {index // 2 + 1}"
            handles.append(module.register_forward_hook(forward_hook(name)))
            # The full backward hook is the supported one. The older
            # register_backward_hook is deprecated: it reported wrong gradients
            # for modules made of several operations.
            handles.append(module.register_full_backward_hook(backward_hook(name)))
            handles.append(module.register_full_backward_pre_hook(backward_pre_hook(name)))
    try:
        x = torch.randn(256, width, generator=g)
        model(x).pow(2).mean().backward()
    finally:
        # A hook left behind keeps firing on every later call and leaks memory.
        for handle in handles:
            handle.remove()
    names = list(stats)
    return {
        "layers": names,
        "activation std": [stats[n]["activation std"] for n in names],
        "activation mean": [stats[n]["activation mean"] for n in names],
        "gradient norm": [stats[n]["gradient norm"] for n in names],
        "gradient max": [stats[n]["gradient max"] for n in names],
    }


@demo("Global hooks: one hook for every module in the process")
def global_hooks() -> dict[str, Any]:
    """The hooks in `torch.nn.modules.module` fire for all modules, present and future.

    Profilers and debuggers use them to trace a model they did not build. They
    are process-wide state, so they are removed in a `finally` block.
    """
    calls: list[str] = []
    registrations: list[str] = []

    def forward_pre(module: nn.Module, args: tuple) -> None:
        calls.append(f"forward-pre {type(module).__name__}")

    def forward(module: nn.Module, args: tuple, output: Any) -> None:
        calls.append(f"forward {type(module).__name__}")

    def backward_pre(module: nn.Module, grad_output: tuple) -> None:
        calls.append(f"backward-pre {type(module).__name__}")

    def backward(module: nn.Module, grad_input: tuple, grad_output: tuple) -> None:
        calls.append(f"backward {type(module).__name__}")

    def on_parameter(module: nn.Module, name: str, param: Any) -> None:
        registrations.append(f"parameter {type(module).__name__}.{name}")

    def on_buffer(module: nn.Module, name: str, buffer: Any) -> None:
        registrations.append(f"buffer {type(module).__name__}.{name}")

    def on_module(module: nn.Module, name: str, child: nn.Module) -> None:
        registrations.append(f"module {type(module).__name__}.{name}")

    handles = [
        module_hooks.register_module_forward_pre_hook(forward_pre),
        module_hooks.register_module_forward_hook(forward),
        module_hooks.register_module_full_backward_pre_hook(backward_pre),
        module_hooks.register_module_full_backward_hook(backward),
        module_hooks.register_module_parameter_registration_hook(on_parameter),
        module_hooks.register_module_buffer_registration_hook(on_buffer),
        module_hooks.register_module_module_registration_hook(on_module),
    ]
    try:
        # Built after registering: construction itself triggers the registration hooks.
        model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
        model(torch.randn(4, 2, requires_grad=True)).sum().backward()
    finally:
        for handle in handles:
            handle.remove()
    seen = len(calls)
    model(torch.randn(4, 2))
    return {
        "registration events": registrations,
        "call events": calls,
        "events after the hooks were removed": len(calls) - seen,
    }


class LazyScale(nn.modules.lazy.LazyModuleMixin, nn.Module):
    """A custom lazy module: one learnable scale per input feature, size unknown at first."""

    # After the first call the instance turns into this class (None: stay as is).
    cls_to_become = None

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.UninitializedParameter()

    def initialize_parameters(self, x: torch.Tensor) -> None:
        # Called once, with the first input, before forward runs.
        if self.has_uninitialized_params():
            with torch.no_grad():
                self.scale.materialize((x.shape[-1],))
                self.scale.fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


@demo("Lazy modules: shapes inferred at the first call")
def lazy_modules(in_features: int = 7, channels: int = 3) -> dict[str, Any]:
    """Lazy layers leave out the input size and fill it in from the first batch.

    Until that first call the weights do not exist, so anything that needs them
    (an optimizer built from `parameters()`, a custom init, `state_dict` loading
    of shapes) must come after a dry run with a representative input.
    """
    lazy = nn.LazyLinear(4)
    out: dict[str, Any] = {
        "before: type(layer)": type(lazy).__name__,
        "before: type(weight)": type(lazy.weight).__name__,
        "before: is_lazy(weight)": nn.parameter.is_lazy(lazy.weight),
        "before: has_uninitialized_params()": lazy.has_uninitialized_params(),
        "before: repr": repr(lazy),
    }
    try:
        lazy.weight.shape  # noqa: B018  (touching the shape of nothing is an error)
    except RuntimeError as err:
        out["before: weight.shape raises"] = str(err).split(".")[0]
    lazy(torch.zeros(2, in_features))
    # The class itself changes: after the first call it is an ordinary Linear.
    out["after: type(layer)"] = type(lazy).__name__
    out["after: weight.shape"] = tuple(lazy.weight.shape)
    out["after: is_lazy(weight)"] = nn.parameter.is_lazy(lazy.weight)

    conv = nn.LazyConv2d(8, kernel_size=3)
    conv(torch.zeros(1, channels, 16, 16))
    out["LazyConv2d -> type, weight.shape"] = (type(conv).__name__, tuple(conv.weight.shape))

    # Buffers can be lazy too: the running statistics of a lazy batch norm.
    bn = nn.LazyBatchNorm1d()
    out["LazyBatchNorm1d: running_mean is an UninitializedBuffer before"] = isinstance(
        bn.running_mean, nn.UninitializedBuffer
    )
    bn(torch.zeros(4, in_features))
    out["LazyBatchNorm1d: running_mean.shape after"] = tuple(bn.running_mean.shape)

    # A whole network of lazy layers needs one dry run to materialise everything.
    net = nn.Sequential(nn.LazyLinear(16), nn.ReLU(), nn.LazyLinear(2), LazyScale())
    out["network: uninitialized layers before"] = sum(
        isinstance(m, nn.modules.lazy.LazyModuleMixin) and m.has_uninitialized_params() for m in net
    )
    with torch.no_grad():
        net(torch.zeros(1, in_features))
    out["network: parameter shapes after one dry run"] = {
        n: tuple(p.shape) for n, p in net.named_parameters()
    }
    return out


@demo("ModuleTracker: which module is running right now?")
def module_tracker() -> dict[str, Any]:
    """Ask, from inside any function, which modules are currently executing.

    `ModuleTracker` installs global forward hooks plus autograd hooks, so the
    answer is available in the forward pass and again in the backward pass. It
    is the building block for tools that attribute cost to layers (the FLOP
    counter in `torch.utils.flop_counter` uses it).
    """
    model = Net()
    seen_forward: dict[str, list[str]] = {}
    seen_backward: list[list[str]] = []

    with ModuleTracker() as tracker:

        def probe(module: nn.Module, args: tuple) -> None:
            # tracker.parents holds the fully qualified names of every module
            # whose forward is on the call stack; "Global" is always present.
            seen_forward[type(module).__name__] = sorted(tracker.parents)

        def grad_probe(grad: torch.Tensor) -> None:
            seen_backward.append([*sorted(tracker.parents), f"is_bw={tracker.is_bw}"])

        # A pre-hook, so that the probe runs while the layer is still "open".
        handle = model.body[1].linear.register_forward_pre_hook(probe)
        out = model(torch.randn(4, 4, requires_grad=True))
        out.register_hook(grad_probe)
        in_forward = tracker.is_bw
        out.sum().backward()
        handle.remove()
    return {
        "parents while body.1.linear ran": seen_forward["Linear"],
        "is_bw during the forward pass": in_forward,
        "parents when the output's gradient arrived": seen_backward[0],
    }


@demo("Aliases: torch.nn names are re-exports")
def aliases() -> dict[str, Any]:
    """`nn.Linear` and `nn.modules.linear.Linear` are the same object.

    The docs list both spellings. Error messages, `repr(type(layer))` and
    pickled checkpoints use the long one, which is why it is worth recognising.
    """
    # `is` and not `==`: the claim is that there is one class object with two names.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pairs = {
            "nn.Linear is nn.modules.linear.Linear": nn.Linear is nn.modules.linear.Linear,
            "nn.Conv2d is nn.modules.conv.Conv2d": nn.Conv2d is nn.modules.conv.Conv2d,
            "nn.Sequential is nn.modules.container.Sequential": nn.Sequential
            is nn.modules.container.Sequential,
            "nn.Module is nn.modules.module.Module": nn.Module is nn.modules.module.Module,
            "nn.Parameter is nn.parameter.Parameter": nn.Parameter is nn.parameter.Parameter,
        }
    return pairs | {
        "nn.Linear.__module__": nn.Linear.__module__,
        "repr(type(nn.Linear(1, 1)))": repr(type(nn.Linear(1, 1))),
        "public classes in torch.nn that are Module subclasses": sum(
            isinstance(obj, type) and issubclass(obj, nn.Module) for obj in vars(nn).values()
        ),
    }
