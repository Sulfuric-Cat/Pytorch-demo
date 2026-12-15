"""core/38 · Custom operators and __torch_function__.

PyTorch has two extension points for "make torch understand my code". A custom
operator (torch.library) turns a function torch cannot look into, such as NumPy,
plain Python or a hand-written kernel, into a real operator that autograd, vmap,
autocast, torch.compile and torch.export all handle. The __torch_function__
protocol (torch.overrides) goes the other way: it lets your own types take over
torch functions. Knowing both explains how tensor subclasses, fake tensors and
compilers hook into every call.

Docs: https://docs.pytorch.org/docs/2.15/library.html
      https://docs.pytorch.org/docs/2.15/torch.overrides.html
      https://docs.pytorch.org/docs/2.15/torch.html#tags
      https://docs.pytorch.org/docs/2.15/notes/extending.html
      https://docs.pytorch.org/tutorials/advanced/custom_ops_landing_page.html
"""

from __future__ import annotations

import contextlib
import gc
import inspect
import io
import itertools
import os
import re
import warnings
import weakref
from collections.abc import Callable
from typing import Any, ClassVar

import torch
from torch import Tensor, nn
from torch import overrides as ov
from torch.library import Library, fallthrough_kernel
from torch.utils import backend_registration
from torch.utils._python_dispatch import TorchDispatchMode

from torch_tour.env import pick_device, require
from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/38",
    title="Custom operators and `__torch_function__`",
    summary=(
        "Defining operators with torch.library.custom_op and teaching them autograd, fake "
        "tensors, vmap, autocast and dispatch modes; checking them with opcheck; using them in "
        "torch.export and torch.compile; the low-level Library API; operator tags; the "
        "__torch_function__ protocol for duck types and tensor subclasses; and torch.utils "
        "helpers for swapping tensors and naming backends."
    ),
    apis=(
        Api("torch.library.custom_op"),
        Api("torch.library.infer_schema"),
        Api("torch.library.register_fake"),
        Api("torch.library.register_autograd"),
        Api("torch.library.register_vmap"),
        Api("torch.library.register_autocast"),
        Api("torch.library.register_torch_dispatch"),
        Api("torch.library.register_kernel"),
        Api("torch.library.get_kernel"),
        Api("torch.library.get_ctx"),
        Api("torch.library.opcheck"),
        Api("torch.library.triton_op"),
        Api("torch.library.wrap_triton"),
        Api("torch.library.Library"),
        Api("torch.library.Library.define"),
        Api("torch.library.Library.impl"),
        Api("torch.library.Library.register_symm_mem_args"),
        Api("torch.library.define"),
        Api("torch.library.impl"),
        Api("torch.library.fallthrough_kernel"),
        Api("torch.Tag"),
        Api("torch.Tag.name"),
        Api("torch.overrides.has_torch_function"),
        Api("torch.overrides.handle_torch_function"),
        Api("torch.overrides.wrap_torch_function"),
        Api("torch.overrides.redispatch_function"),
        Api("torch.overrides.get_overridable_functions"),
        Api("torch.overrides.get_ignored_functions"),
        Api("torch.overrides.get_testing_overrides"),
        Api("torch.overrides.is_tensor_like"),
        Api("torch.overrides.is_tensor_method_or_property"),
        Api("torch.overrides.resolve_name"),
        Api("torch.utils.swap_tensors"),
        Api("torch.utils.set_module"),
        Api("torch.utils.get_cpp_backtrace"),
        Api("torch.utils.backend_registration.rename_privateuse1_backend"),
        Api("torch.utils.backend_registration.generate_methods_for_privateuse1_backend"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/library.html",
        "https://docs.pytorch.org/docs/2.15/torch.overrides.html",
        "https://docs.pytorch.org/docs/2.15/notes/extending.html",
        "https://docs.pytorch.org/tutorials/advanced/custom_ops_landing_page.html",
        "https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html",
    ),
)

# Operators live in one process-wide registry and cannot be redefined. Every
# demo run therefore uses a fresh namespace, so running a notebook cell twice
# defines new operators instead of failing with "already registered".
_RUN = itertools.count()


def _namespace(tag: str) -> str:
    return f"tour_{tag}_{os.getpid()}_{next(_RUN)}"


def _error(err: BaseException, width: int = 220) -> str:
    lines = [line for line in str(err).strip().splitlines() if line.strip()]
    first = lines[0] if lines else ""
    return f"{type(err).__name__}: {first[:width]}"


@contextlib.contextmanager
def _quiet() -> Any:
    """Silence warnings and printed output; tracing failures print whole graphs."""
    sink = io.StringIO()
    with (
        contextlib.redirect_stdout(sink),
        contextlib.redirect_stderr(sink),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        yield sink


@demo("custom_op: a function becomes an operator")
def custom_op_basics(scale: float = 2.0) -> dict[str, Any]:
    """Wrap a function, read the schema torch inferred, then add fake and autograd support.

    Until register_fake and register_autograd are called, the operator runs but
    cannot be traced or differentiated; the real errors show what is missing.
    """
    ns = _namespace("basics")

    # The type annotations are required: they become the operator's schema.
    # mutates_args=() promises that no input is written to.
    @torch.library.custom_op(f"{ns}::scaled_sin", mutates_args=())
    def scaled_sin(x: Tensor, scale: float = 1.0) -> Tensor:
        # .numpy() would also be allowed here: torch never looks inside.
        return x.sin() * scale

    x = torch.linspace(-2, 2, 5, requires_grad=True)
    out = scaled_sin(x, scale)
    before: dict[str, str] = {}
    try:
        out.sum().backward()
        before["backward"] = "ran"
    except RuntimeError as err:
        before["backward"] = _error(err)

    class Uses(nn.Module):
        def forward(self, t: Tensor) -> Tensor:
            return scaled_sin(t, scale)

    try:
        with _quiet():
            torch.export.export(Uses(), (x.detach(),))
        before["torch.export"] = "exported"
    except RuntimeError as err:
        before["torch.export"] = _error(err)

    # The fake implementation says what the output looks like (shape, dtype,
    # device) without computing it. Compilers and export call it on fake tensors.
    @scaled_sin.register_fake
    def _(x: Tensor, scale: float = 1.0) -> Tensor:
        return torch.empty_like(x)

    # setup_context runs after the forward and saves what backward needs.
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
        t, s = inputs
        ctx.save_for_backward(t)
        ctx.scale = s

    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:
        (t,) = ctx.saved_tensors
        # One gradient per input; None for the non-tensor scale.
        return grad * t.cos() * ctx.scale, None

    scaled_sin.register_autograd(backward, setup_context=setup_context)

    x.grad = None
    scaled_sin(x, scale).sum().backward()
    with _quiet():
        program = torch.export.export(Uses(), (x.detach(),))
    double = x.detach().double().requires_grad_()
    return {
        "qualified name": f"{ns}::scaled_sin",
        "inferred schema": str(getattr(torch.ops, ns).scaled_sin.default._schema),
        "type of the decorated function": type(scaled_sin).__name__,
        "output equals x.sin() * scale": torch.allclose(out, x.sin() * scale),
        "before registrations": before,
        "after: grad equals scale * cos(x)": torch.allclose(x.grad, scale * x.detach().cos()),
        "after: gradcheck": torch.autograd.gradcheck(lambda t: scaled_sin(t, scale), (double,)),
        "after: exported operators": [
            str(n.target) for n in program.graph.nodes if n.op == "call_function"
        ],
    }


@demo("infer_schema: from type hints to a schema string")
def schemas() -> list[dict[str, str]]:
    """What each Python annotation becomes in the operator schema."""

    def plain(x: Tensor, scale: float = 1.0) -> Tensor: ...

    def ints_and_lists(x: Tensor, n: int, dims: list[int], flags: list[bool]) -> Tensor: ...

    def optional(x: Tensor, bias: Tensor | None = None, name: str = "a") -> Tensor: ...

    def two_outputs(x: Tensor) -> tuple[Tensor, Tensor]: ...

    def writes_out(x: Tensor, out: Tensor) -> None: ...

    def devices_and_dtypes(x: Tensor, device: torch.device, dtype: torch.dtype) -> Tensor: ...

    cases: list[tuple[str, Callable[..., Any], Any]] = [
        ("Tensor and float with a default", plain, ()),
        ("int, list[int], list[bool]", ints_and_lists, ()),
        ("Optional tensor and a str", optional, ()),
        ("two outputs", two_outputs, ()),
        # A mutated argument gets an alias annotation (a1!): "writes to its input".
        ("mutates 'out', returns None", writes_out, {"out"}),
        ("torch.device and torch.dtype", devices_and_dtypes, ()),
    ]
    rows = [
        {
            "case": label,
            "Python signature": str(inspect.signature(fn)).replace("torch.", ""),
            "infer_schema": torch.library.infer_schema(fn, mutates_args=mutates, op_name="f"),
        }
        for label, fn, mutates in cases
    ]

    def untyped(x, y):
        return x

    try:
        torch.library.infer_schema(untyped, mutates_args=())
        failure = "inferred"
    except ValueError as err:
        failure = _error(err)
    rows.append({"case": "no annotations", "Python signature": "(x, y)", "infer_schema": failure})
    return rows


_TESTS = (
    "test_schema",
    "test_autograd_registration",
    "test_faketensor",
    "test_aot_dispatch_dynamic",
)


def _gradcheck(op: Callable[..., Tensor], x: Tensor) -> str:
    try:
        torch.autograd.gradcheck(op, (x,))
        return "SUCCESS"
    except Exception as err:
        return _error(err, 400)


@demo("opcheck: a correct operator and four subtly wrong ones")
def opcheck_matrix(size: int = 4) -> dict[str, Any]:
    """Run torch.library.opcheck on five operators, plus gradcheck for the gradient math.

    Each wrong operator works in a plain call; only a check notices the mistake.
    """
    ns = _namespace("opcheck")
    ops: dict[str, Any] = {}

    def setup(ctx: Any, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        ctx.save_for_backward(inputs[0])

    @torch.library.custom_op(f"{ns}::good", mutates_args=())
    def good(x: Tensor) -> Tensor:
        return x.sin()

    good.register_fake(lambda x: torch.empty_like(x))
    good.register_autograd(lambda ctx, g: g * ctx.saved_tensors[0].cos(), setup_context=setup)
    ops["correct"] = good

    # Writes to x but declares mutates_args=(): compilers may then reorder or
    # drop the write. (opcheck finds a write by its effect: x.mul_(1.0) would
    # go unnoticed.)
    @torch.library.custom_op(f"{ns}::sneaky_mutation", mutates_args=())
    def sneaky(x: Tensor) -> Tensor:
        x.add_(1.0)
        return x.sin()

    sneaky.register_fake(lambda x: torch.empty_like(x))
    sneaky.register_autograd(lambda ctx, g: g * ctx.saved_tensors[0].cos(), setup_context=setup)
    ops["undeclared mutation"] = sneaky

    # The fake always promises float32; the real kernel follows the input
    # dtype (float64 in this check).
    @torch.library.custom_op(f"{ns}::wrong_fake", mutates_args=())
    def wrong_fake(x: Tensor) -> Tensor:
        return x.sin()

    wrong_fake.register_fake(lambda x: torch.empty_like(x, dtype=torch.float32))
    wrong_fake.register_autograd(lambda ctx, g: g * ctx.saved_tensors[0].cos(), setup_context=setup)
    ops["fake returns wrong dtype"] = wrong_fake

    # Custom operators must return new tensors; a view of an input breaks the
    # aliasing assumptions every tracer makes.
    @torch.library.custom_op(f"{ns}::returns_view", mutates_args=())
    def returns_view(x: Tensor) -> Tensor:
        return x.view(-1)

    returns_view.register_fake(lambda x: x.new_empty(x.numel()))
    ops["output is a view of the input"] = returns_view

    # opcheck tests that autograd is registered correctly, not that the
    # formula is right: d/dx sin(x) is cos(x), not sin(x).
    @torch.library.custom_op(f"{ns}::wrong_gradient", mutates_args=())
    def wrong_grad(x: Tensor) -> Tensor:
        return x.sin()

    wrong_grad.register_fake(lambda x: torch.empty_like(x))
    wrong_grad.register_autograd(lambda ctx, g: g * ctx.saved_tensors[0].sin(), setup_context=setup)
    ops["wrong gradient formula"] = wrong_grad

    generator = torch.Generator().manual_seed(0)
    matrix: dict[str, dict[str, str]] = {}
    messages: dict[str, dict[str, str]] = {}
    for label, op in ops.items():
        # gradcheck compares with finite differences, which needs float64.
        x = torch.randn(size, generator=generator, dtype=torch.float64, requires_grad=True)
        with _quiet():
            report = torch.library.opcheck(op, (x,), raise_exception=False)
            report["gradcheck"] = _gradcheck(op, x)
        matrix[label] = {}
        for test in (*_TESTS, "gradcheck"):
            outcome = report.get(test, "not run")
            verdict = "pass" if outcome == "SUCCESS" else "n/a" if outcome == "not run" else "fail"
            matrix[label][test] = verdict
            if verdict == "fail":
                text = outcome if isinstance(outcome, str) else _error(outcome, 400)
                # Drop the module path the custom-op error message includes.
                text = re.sub(r" \(with implementation in <module [^>]*>\)", "", text)[:200]
                messages.setdefault(label, {})[test] = text
    return {"verdicts": matrix, "first failure message per check": messages}


@demo("vmap, autocast and dispatch-mode rules")
def more_registrations(batch: int = 4) -> dict[str, Any]:
    """register_vmap, register_autocast and register_torch_dispatch on one operator."""
    ns = _namespace("rules")

    @torch.library.custom_op(f"{ns}::scaled_mm", mutates_args=())
    def scaled_mm(a: Tensor, b: Tensor) -> Tensor:
        seen.append(a.dtype)
        return (a @ b) * 2

    scaled_mm.register_fake(lambda a, b: a.new_empty(*a.shape[:-1], b.shape[-1]))
    seen: list[torch.dtype] = []
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(batch, 2, 3, generator=generator)
    b = torch.randn(batch, 3, 4, generator=generator)
    expected = (a @ b) * 2

    # Without a rule vmap still works through a slow per-sample loop, and says so.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        looped = torch.vmap(scaled_mm)(a, b)
    fallback_warning = next((str(w.message) for w in caught), "no warning")

    calls: list[dict[str, Any]] = []

    # A vmap rule receives the batched tensors whole, plus which dimension of
    # each is the batch (None: not batched), and runs once for the batch.
    def batched(info: Any, in_dims: tuple[int | None, ...], a: Tensor, b: Tensor) -> Any:
        calls.append({"batch_size": info.batch_size, "in_dims": in_dims})
        a = a.movedim(in_dims[0], 0) if in_dims[0] is not None else a.unsqueeze(0)
        b = b.movedim(in_dims[1], 0) if in_dims[1] is not None else b.unsqueeze(0)
        return scaled_mm(a, b), 0

    scaled_mm.register_vmap(batched)
    with_rule = torch.vmap(scaled_mm)(a, b)
    shared = torch.vmap(scaled_mm, in_dims=(0, None))(a, b[0])

    # Under autocast an operator without a rule runs with float32 inputs (and
    # the matmul inside it is autocast on its own). A rule casts the inputs
    # first and runs the operator with autocast switched off.
    seen.clear()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        no_rule = scaled_mm(a[0], b[0]).dtype
    torch.library.register_autocast(scaled_mm, "cpu", torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        rule = scaled_mm(a[0], b[0]).dtype
    inputs_seen = [str(d) for d in seen]

    class Recorder(TorchDispatchMode):
        """Records every operator that reaches the Python dispatch key."""

        def __init__(self) -> None:
            super().__init__()
            self.seen: list[str] = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.seen.append(str(func))
            return func(*args, **(kwargs or {}))

    # Index outside the modes: inside, the indexing would be recorded too.
    a0, b0 = a[0], b[0]
    with Recorder() as plain:
        scaled_mm(a0, b0)

    # A rule for this operator under this mode replaces the mode's generic
    # handler, for this operator only.
    @scaled_mm.register_torch_dispatch(Recorder)
    def _(mode: Recorder, func: Any, types: Any, args: Any, kwargs: Any) -> Tensor:
        mode.seen.append(f"rule for {func}: inputs {[tuple(t.shape) for t in args]}")
        return func(*args, **kwargs)

    with Recorder() as ruled:
        scaled_mm(a0, b0)
    return {
        "vmap without a rule": torch.allclose(looped, expected, atol=1e-6),
        "vmap fallback warning": fallback_warning.split(". ")[0],
        "vmap with the rule": torch.allclose(with_rule, expected, atol=1e-6),
        "b shared across the batch": torch.allclose(shared, (a @ b[0]) * 2, atol=1e-6),
        "calls of the vmap rule": calls,
        "autocast bfloat16, no rule: output dtype": str(no_rule),
        "autocast bfloat16, with rule: output dtype": str(rule),
        "input dtypes the kernel saw (no rule, rule)": inputs_seen,
        "TorchDispatchMode saw": plain.seen,
        "with register_torch_dispatch": ruled.seen,
    }


@demo("Kernels per device: register_kernel, set_kernel_enabled, get_kernel")
def kernels_per_device() -> dict[str, Any]:
    """Give an operator a CPU-specific kernel, switch it off, and fetch kernels directly."""
    ns = _namespace("kernels")
    device = pick_device()

    # Without device_types the body serves every device.
    @torch.library.custom_op(f"{ns}::scale", mutates_args=())
    def scale(x: Tensor) -> Tensor:
        return x * 2

    # A CPU kernel that takes precedence over the body on CPU. It multiplies by
    # 3 instead of 2 only so that the output shows which kernel ran.
    @scale.register_kernel("cpu")
    def _(x: Tensor) -> Tensor:
        return x * 3

    cpu = torch.ones(2)
    with_kernel = scale(cpu).tolist()
    # set_kernel_enabled switches a register_kernel kernel off temporarily; the
    # body takes over again.
    with scale.set_kernel_enabled("cpu", enabled=False):
        disabled = scale(cpu).tolist()
    after = scale(cpu).tolist()

    # device_types restricts the body itself to the listed devices.
    @torch.library.custom_op(f"{ns}::cpu_only", mutates_args=(), device_types="cpu")
    def cpu_only(x: Tensor) -> Tensor:
        return x * 2

    if device.type == "cpu":
        elsewhere = "only a CPU on this machine: nothing else to try"
    else:
        try:
            elsewhere = str(cpu_only(torch.ones(2, device=device)).tolist())
        except Exception as err:
            elsewhere = _error(err, 160)

    # get_kernel returns what the dispatcher would run for one key; calling it
    # skips every layer above that key (autograd, autocast, modes).
    kernel = torch.library.get_kernel("aten::add.Tensor", "CPU")
    keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.CPU)
    direct = kernel.call_boxed(keyset, torch.ones(2), torch.ones(2), alpha=3)
    return {
        "device": str(device),
        "body x * 2, cpu kernel x * 3: scale(ones) on cpu": with_kernel,
        "inside set_kernel_enabled('cpu', enabled=False)": disabled,
        "after the with-block": after,
        "scale on the picked device": scale(torch.ones(2, device=device)).tolist(),
        "device_types='cpu' op on another device": elsewhere,
        "get_kernel('aten::add.Tensor', 'CPU')": repr(kernel),
        "call_boxed(keyset, ones, ones, alpha=3)": direct.tolist(),
    }


def _running_max(x: Tensor) -> Tensor:
    """Plain Python on the values: opaque to every tracer."""
    values = list(itertools.accumulate(x.tolist(), max))
    return torch.tensor(values, dtype=x.dtype, device=x.device)


@demo("Inside torch.export and torch.compile")
def in_export_and_compile(n: int = 6) -> dict[str, Any]:
    """The same Python code called directly and wrapped in a custom operator."""
    ns = _namespace("trace")

    @torch.library.custom_op(f"{ns}::running_max", mutates_args=())
    def running_max(x: Tensor) -> Tensor:
        return _running_max(x)

    running_max.register_fake(lambda x: torch.empty_like(x))

    # A data-dependent output size: the fake implementation cannot know it, so
    # it asks get_ctx() for a new symbolic size.
    @torch.library.custom_op(f"{ns}::positives", mutates_args=())
    def positives(x: Tensor) -> Tensor:
        return x[x > 0].clone()

    @positives.register_fake
    def _(x: Tensor) -> Tensor:
        size = torch.library.get_ctx().new_dynamic_size()
        return x.new_empty(size)

    class Plain(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return _running_max(x * 2) + 1

    class Wrapped(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return running_max(x * 2) + 1

    class CountsPositives(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return positives(x).sum()

    x = torch.randn(n, generator=torch.Generator().manual_seed(0))
    rows = []
    try:
        for cls in (Plain, Wrapped):
            with _quiet():
                explained = torch._dynamo.explain(cls())(x)
            try:
                with _quiet():
                    ep = torch.export.export(cls(), (x,))
                exported = ", ".join(
                    str(node.target) for node in ep.graph.nodes if node.op == "call_function"
                )
            except Exception as err:
                exported = _error(err, 120)
            try:
                with _quiet():
                    compiled = torch.compile(cls(), backend="eager", fullgraph=True)
                    same = torch.allclose(compiled(x), cls()(x))
                fullgraph = f"compiled, equals eager: {same}"
            except Exception as err:
                fullgraph = _error(err, 120)
            finally:
                torch.compiler.reset()
            rows.append(
                {
                    "module": cls.__name__,
                    "torch.compile graphs": explained.graph_count,
                    "graph breaks": explained.graph_break_count,
                    "fullgraph=True": fullgraph,
                    "torch.export": exported,
                }
            )
    finally:
        torch.compiler.reset()
    with _quiet():
        program = torch.export.export(CountsPositives(), (x,))
    return {
        "same code, called directly and as an operator": rows,
        "dynamic output size: operators": [
            str(node.target) for node in program.graph.nodes if node.op == "call_function"
        ],
        # u0 is an unbacked symbol: a size known only when the program runs.
        "dynamic output size: range_constraints": {
            str(k): str(v) for k, v in program.range_constraints.items()
        },
        "exported program equals eager": torch.allclose(program.module()(x), CountsPositives()(x)),
    }


@demo("The low-level Library API")
def low_level_library() -> dict[str, Any]:
    """Define an operator by schema, give it kernels per dispatch key, override and restore."""
    ns = _namespace("lib")
    # "DEF" creates a namespace this object owns. Deleting the Library object
    # removes everything registered through it: the cleanup custom_op lacks.
    lib = Library(ns, "DEF")
    name = lib.define("clamp_pos(Tensor x, float limit) -> Tensor")
    lib.impl("clamp_pos", lambda x, limit: x.clamp(0, limit), "CPU")
    # A Meta kernel computes shapes only; it is what tracing with fake tensors uses.
    lib.impl("clamp_pos", lambda x, limit: torch.empty_like(x), "Meta")
    op = getattr(torch.ops, ns).clamp_pos.default
    values = torch.tensor([-1.0, 0.5, 3.0])
    out = op(values, 1.0).tolist()
    meta = op(torch.empty(7, device="meta"), 1.0)

    # The same, through the function forms with a qualified name.
    torch.library.define(f"{ns}::twice", "(Tensor x) -> Tensor", lib=lib)
    # "default" means "for every device", fine for code made of torch operations.
    torch.library.impl(f"{ns}::twice", "default", lambda x: x * 2, lib=lib)
    twice = getattr(torch.ops, ns).twice(torch.ones(2)).tolist()

    # An operator without an autograd kernel warns when backward reaches it.
    # For a non-differentiable operator, a fallthrough on the Autograd key
    # says "nothing to do here, go to the next key" and removes the warning.
    lib.define("sign_a(Tensor x) -> Tensor")
    lib.define("sign_b(Tensor x) -> Tensor")
    lib.impl("sign_a", lambda x: x.sign(), "CPU")
    lib.impl("sign_b", lambda x: x.sign(), "CPU")
    lib.impl("sign_b", fallthrough_kernel, "Autograd")
    warned = {}
    for label in ("sign_a", "sign_b"):
        x = torch.tensor([-2.0, 3.0], requires_grad=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            getattr(getattr(torch.ops, ns), label)(x).sum().backward()
        warned[label] = [str(w.message).split(": ", 1)[-1][:70] for w in caught] or "none"

    # Override the CPU kernel from a second Library of kind "IMPL", calling the
    # original kernel from inside. with_keyset=True passes the dispatch key set
    # that call_boxed needs.
    original = torch.library.get_kernel(op, "CPU")
    override = Library(ns, "IMPL")

    def times_ten(keyset: Any, x: Tensor, limit: float) -> Tensor:
        return original.call_boxed(keyset, x, limit) * 10

    with _quiet():
        override.impl("clamp_pos", times_ten, "CPU", with_keyset=True)
    overridden = op(values, 1.0).tolist()
    del override
    gc.collect()
    restored = op(values, 1.0).tolist()

    # Metadata for torch.compile: which arguments must live in symmetric
    # (peer-to-peer) memory. It needs a group_name argument; nothing runs here.
    lib.define("all_reduce_sketch(Tensor input, str group_name) -> Tensor")
    lib.register_symm_mem_args("all_reduce_sketch", ["input"])

    del lib
    gc.collect()
    return {
        "define returned": name,
        "schema": str(op._schema),
        "CPU kernel": out,
        "Meta kernel: output": f"{meta.device}, shape {tuple(meta.shape)}",
        "torch.library.define + impl('default')": twice,
        "backward warnings without / with fallthrough": warned,
        "override calling the original kernel": overridden,
        "after deleting the override": restored,
        "operator still exists after del lib": hasattr(getattr(torch.ops, ns), "twice"),
    }


@demo("Operator tags")
def operator_tags() -> dict[str, Any]:
    """torch.Tag labels that compilers read from an operator's OpOverload."""
    aten = torch.ops.aten
    examples = {
        "aten.add.Tensor": aten.add.Tensor,
        "aten.add_.Tensor": aten.add_.Tensor,
        "aten.sin.out": aten.sin.out,
        "aten.view.default": aten.view.default,
        "aten.nonzero.default": aten.nonzero.default,
        "aten.randn.default": aten.randn.default,
        "aten.mm.default": aten.mm.default,
        "aten.sum.default": aten.sum.default,
    }
    rows = [
        {"operator": name, "tags": ", ".join(tag.name for tag in op.tags)}
        for name, op in examples.items()
    ]
    ns = _namespace("tags")

    # custom_op accepts tags too. pt2_compliant_tag is added automatically:
    # custom_op operators are built to work with torch.compile.
    @torch.library.custom_op(f"{ns}::triple", mutates_args=(), tags=(torch.Tag.pointwise,))
    def triple(x: Tensor) -> Tensor:
        return x * 3

    custom = getattr(torch.ops, ns).triple.default
    return {
        "tags of some aten operators": rows,
        "custom_op with tags=(torch.Tag.pointwise,)": [tag.name for tag in custom.tags],
        "every torch.Tag": [tag.name for tag in torch.Tag.__members__.values()],
        "torch.Tag.pointwise in aten.add.Tensor.tags": torch.Tag.pointwise in aten.add.Tensor.tags,
    }


@demo("triton_op and wrap_triton", requires=("triton",))
def triton_custom_op(n: int = 1000) -> dict[str, Any]:
    """An operator implemented by a Triton kernel, visible to torch.compile.

    custom_op is opaque to the compiler; triton_op lets it see (and fuse around)
    the kernel. Triton needs a GPU, so this demo is skipped elsewhere.
    """
    require("triton")
    import triton
    from triton import language as tl

    @triton.jit
    def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(axis=0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, x + y, mask=mask)

    ns = _namespace("triton")

    @torch.library.triton_op(f"{ns}::add", mutates_args=())
    def add(x: Tensor, y: Tensor) -> Tensor:
        out = torch.empty_like(x)
        n_elements = out.numel()

        def grid(meta: dict[str, int]) -> tuple[int]:
            return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

        # wrap_triton makes the kernel launch traceable by torch.compile.
        torch.library.wrap_triton(add_kernel)[grid](x, y, out, n_elements, BLOCK_SIZE=128)
        return out

    device = pick_device()
    x = torch.randn(n, device=device)
    y = torch.randn(n, device=device)
    try:
        compiled = torch.compile(add, fullgraph=True)
        result = compiled(x, y)
    finally:
        torch.compiler.reset()
    return {"device": str(device), "equals x + y": torch.allclose(result, x + y)}


class Interval:
    """A duck type: an interval [lo, hi] per element, not a Tensor subclass."""

    handled: ClassVar[dict[Callable[..., Any], Callable[..., Any]]] = {}

    def __init__(self, lo: Any, hi: Any) -> None:
        self.lo = torch.as_tensor(lo, dtype=torch.float32)
        self.hi = torch.as_tensor(hi, dtype=torch.float32)

    def __repr__(self) -> str:
        return f"Interval(lo={self.lo.tolist()}, hi={self.hi.tolist()})"

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        # Return NotImplemented for anything unknown, so torch can try the
        # other arguments' handlers and then raise a clear TypeError.
        if func not in cls.handled:
            return NotImplemented
        return cls.handled[func](*args, **(kwargs or {}))


def _implements(func: Callable[..., Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def register(impl: Callable[..., Any]) -> Callable[..., Any]:
        Interval.handled[func] = impl
        return impl

    return register


def _as_interval(value: Any) -> Interval:
    return value if isinstance(value, Interval) else Interval(value, value)


@_implements(torch.add)
def _interval_add(a: Any, b: Any, alpha: float = 1) -> Interval:
    a, b = _as_interval(a), _as_interval(b)
    return Interval(a.lo + alpha * b.lo, a.hi + alpha * b.hi)


@_implements(torch.exp)
def _interval_exp(a: Interval) -> Interval:
    # exp is increasing, so the bounds map to bounds.
    return Interval(a.lo.exp(), a.hi.exp())


def softplus_shift(x: Any, shift: float = 1.0) -> Any:
    """A library function that supports __torch_function__ the explicit way."""
    if ov.has_torch_function((x,)):
        return ov.handle_torch_function(softplus_shift, (x,), x, shift=shift)
    return torch.log1p(torch.exp(x)) + shift


@_implements(softplus_shift)
def _interval_softplus(x: Interval, shift: float = 1.0) -> Interval:
    return Interval(torch.log1p(x.lo.exp()) + shift, torch.log1p(x.hi.exp()) + shift)


# The decorator form: the dispatcher function returns the arguments to check.
@ov.wrap_torch_function(lambda x, k=3: (x,))
def odd_power(x: Any, k: int = 3) -> Any:
    """x ** k for odd k, which keeps the order of the bounds."""
    return x**k


@_implements(odd_power)
def _interval_odd_power(x: Interval, k: int = 3) -> Interval:
    return Interval(x.lo**k, x.hi**k)


@demo("__torch_function__ on a duck type")
def duck_typed(lo: float = 0.0, width: float = 1.0) -> dict[str, Any]:
    """An Interval class that torch functions accept, without being a Tensor."""
    interval = Interval([lo, lo - 1.0], [lo + width, lo - 1.0 + width])
    try:
        torch.sin(interval)
        unsupported = "ran"
    except TypeError as err:
        unsupported = _error(err, 160)
    return {
        "torch.add(interval, 10)": repr(torch.add(interval, torch.tensor(10.0))),
        "torch.exp(interval)": repr(torch.exp(interval)),
        "torch.sin(interval): not handled": unsupported,
        "softplus_shift(interval) via handle_torch_function": repr(softplus_shift(interval)),
        "softplus_shift(tensor): normal path": softplus_shift(torch.zeros(2)).tolist(),
        "odd_power(interval) via wrap_torch_function": repr(odd_power(interval)),
        "odd_power(tensor)": odd_power(torch.tensor([2.0])).tolist(),
        "has_torch_function((interval,))": ov.has_torch_function((interval,)),
        "has_torch_function((tensor,))": ov.has_torch_function((torch.ones(1),)),
        # "Tensor-like" means: a Tensor, or any type with __torch_function__.
        "is_tensor_like(interval)": ov.is_tensor_like(interval),
        "is_tensor_like(3.0)": ov.is_tensor_like(3.0),
    }


class LoggingTensor(torch.Tensor):
    """A Tensor subclass that records the torch functions called on it."""

    calls: ClassVar[list[str]] = []

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        cls.calls.append(ov.resolve_name(func) or repr(func))
        # The default implementation runs the function and wraps tensor
        # results back into this subclass.
        return super().__torch_function__(func, types, args, kwargs or {})


class NestingTensor(torch.Tensor):
    """Records calls with their nesting depth, using redispatch_function."""

    calls: ClassVar[list[str]] = []
    depth = 0

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        name = ov.resolve_name(func) or getattr(func, "__name__", repr(func))
        cls.calls.append("  " * cls.depth + name)
        cls.depth += 1
        try:
            # Runs func one level down; its result is a plain Tensor, so code
            # after it inside func no longer sees a NestingTensor.
            return ov.redispatch_function(func, types, args, kwargs)
        finally:
            cls.depth -= 1


def scaled_mul(a: Tensor, b: Tensor) -> Tensor:
    if ov.has_torch_function((a, b)):
        return ov.handle_torch_function(scaled_mul, (a, b), a, b)
    return a * b + 1


@demo("__torch_function__ on a Tensor subclass")
def tensor_subclass() -> dict[str, Any]:
    """Which calls a subclass sees, what type comes back, and redispatch_function."""
    # The log is a class attribute; start empty so a re-run shows one run only.
    LoggingTensor.calls = []
    # as_subclass reuses the data and changes only the Python type.
    t = torch.tensor([1.0, -2.0, 3.0]).as_subclass(LoggingTensor)
    result = (t * 2).relu().sum()
    logged = list(LoggingTensor.calls)

    NestingTensor.calls = []
    # scaled_mul is a user function that opts in with handle_torch_function,
    # so the subclass sees it as one call before the operators inside it.
    a = torch.tensor([3.0]).as_subclass(NestingTensor)
    b = torch.tensor([4.0]).as_subclass(NestingTensor)
    nested = scaled_mul(a, b)
    return {
        "calls seen by LoggingTensor": logged,
        "type of the result": type(result).__name__,
        "value": result.item(),
        "calls seen by NestingTensor (indented = inside)": list(NestingTensor.calls),
        "scaled_mul result type": type(nested).__name__,
        "scaled_mul value": nested.tolist(),
    }


@demo("Which functions can be overridden")
def override_registry(top: int = 12) -> dict[str, Any]:
    """The lists torch.overrides keeps, and its helpers for naming functions."""
    overridable = ov.get_overridable_functions()
    per_namespace: dict[str, int] = {}
    for space, funcs in overridable.items():
        # Keys are modules and classes, and also one key per Tensor property
        # (T, H, grad, ...); the properties are counted together.
        if inspect.ismodule(space) or inspect.isclass(space):
            name = space.__name__
        else:
            name = "Tensor properties"
        per_namespace[name] = per_namespace.get(name, 0) + len(funcs)
    largest = dict(sorted(per_namespace.items(), key=lambda kv: -kv[1])[:top])
    ignored = sorted(name for f in ov.get_ignored_functions() if (name := ov.resolve_name(f)))
    testing = ov.get_testing_overrides()
    dummy = testing[torch.add]
    return {
        "overridable functions per namespace (largest)": largest,
        "overridable in total": sum(per_namespace.values()),
        # Ignored functions do not dispatch to __torch_function__, mostly
        # because they take no tensors (for example torch.set_num_threads).
        "ignored functions": len(ignored),
        "some ignored functions": ignored[:8],
        "get_testing_overrides: entries": len(testing),
        "dummy for torch.add: signature": str(inspect.signature(dummy)),
        "dummy for torch.add(1, 2) returns": dummy(1, 2),
        "resolve_name": {
            "torch.add": ov.resolve_name(torch.add),
            "torch.Tensor.add": ov.resolve_name(torch.Tensor.add),
            "F.relu": ov.resolve_name(nn.functional.relu),
            "Tensor.shape getter": ov.resolve_name(torch.Tensor.shape.__get__),
        },
        "is_tensor_method_or_property": {
            "torch.Tensor.add": ov.is_tensor_method_or_property(torch.Tensor.add),
            "torch.add": ov.is_tensor_method_or_property(torch.add),
            "Tensor.shape.__get__": ov.is_tensor_method_or_property(torch.Tensor.shape.__get__),
        },
    }


class _Thing:
    """A class whose __module__ the demo changes on a copy."""


@demo("torch.utils: swap_tensors, set_module, get_cpp_backtrace, PrivateUse1")
def utils_other(frames: int = 4) -> dict[str, Any]:
    """Small torch.utils helpers used by extension and backend authors."""
    a = torch.zeros(2)
    b = torch.ones(3, dtype=torch.float64)
    a.note = "set on a"
    identity = id(a)
    # swap_tensors exchanges everything (data, dtype, class, __dict__) while
    # each Python object keeps its identity: references to `a` see new contents.
    torch.utils.swap_tensors(a, b)
    swapped = {
        "a": a.tolist(),
        "a.dtype": str(a.dtype),
        "a is the same object": id(a) == identity,
        "note now on": "b" if getattr(b, "note", None) else "a",
    }

    # The use: replace a module's parameter in place, so optimizers and other
    # holders of the old object see the new values.
    layer = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
    torch.utils.swap_tensors(layer.weight, nn.Parameter(torch.zeros(2, 2)))
    in_optimizer = optimizer.param_groups[0]["params"][0] is layer.weight

    held = torch.zeros(2)
    watcher = weakref.ref(held)
    try:
        torch.utils.swap_tensors(held, torch.ones(2))
        refused = "swapped"
    except RuntimeError as err:
        refused = _error(err)
    del watcher

    # set_module changes the module a class or function reports, which is
    # how torch makes torch._C classes print as torch.*. A copy is used so the
    # real class is left alone.
    thing = type("_Thing", (_Thing,), {})
    before = repr(thing)
    torch.utils.set_module(thing, "torch_tour.public")
    after = repr(thing)

    backtrace = torch.utils.get_cpp_backtrace(0, frames).strip().splitlines()

    # PrivateUse1 is the dispatch key reserved for an out-of-tree backend.
    # Renaming it and generating methods such as Tensor.my_device() change
    # torch for the rest of the process and cannot be undone, and they only
    # make sense once a C++ backend is registered. So they are described here,
    # not called.
    helpers = {
        fn.__name__: f"{fn.__name__}{inspect.signature(fn)}"
        for fn in (
            backend_registration.rename_privateuse1_backend,
            backend_registration.generate_methods_for_privateuse1_backend,
        )
    }
    return {
        "swap_tensors(a, b)": swapped,
        "optimizer still holds layer.weight": in_optimizer,
        "layer.weight after swapping in zeros": layer.weight.tolist(),
        "swap a tensor that has a weakref": refused,
        "repr before set_module": before,
        "repr after set_module": after,
        "get_cpp_backtrace (first frames)": [line[:90] for line in backtrace],
        "PrivateUse1 helpers (not called)": helpers,
    }
