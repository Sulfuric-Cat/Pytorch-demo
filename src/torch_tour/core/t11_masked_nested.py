"""core/11 · Masked and nested tensors.

Real batches are rarely rectangular: sensors drop readings, sentences have
different lengths. The usual fix, padding plus a hand-written mask, is easy to
get subtly wrong (a padded zero that counts in a mean, a NaN gradient leaking
out of a branch that was never taken). `torch.masked` makes the mask part of
the tensor; `torch.nested` stores ragged sequences without padding at all.
Both are prototypes: their APIs may change, and the docs say nested tensors
are not under active development.

Docs: https://docs.pytorch.org/docs/2.15/masked.html
      https://docs.pytorch.org/docs/2.15/nested.html
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn
from torch.masked import MaskedTensor, as_masked_tensor, masked_tensor
from torch.nn import functional as F

from torch_tour.registry import Api, Topic, demo

_MASKED_FUNCTIONS = (
    "sum mean amax amin prod std var softmax log_softmax softmin normalize cumsum cumprod "
    "logsumexp argmax argmin median norm logaddexp"
)
_NESTED = (
    "nested_tensor as_nested_tensor nested_tensor_from_jagged to_padded_tensor masked_select narrow"
)

TOPIC = Topic(
    id="core/11",
    title="Masked and nested tensors",
    summary=(
        "MaskedTensor and the torch.masked reductions next to NaN tricks and nan* functions, "
        "mask-matching rules and gradients that are truly masked; nested tensors in the "
        "strided and jagged layouts, conversions to and from padding, the memory and compute "
        "that padding wastes, and attention over ragged batches."
    ),
    apis=(
        Api("torch.masked.masked_tensor", stability="prototype"),
        Api("torch.masked.as_masked_tensor", stability="prototype"),
        Api("torch.masked.MaskedTensor", stability="prototype"),
        Api("torch.masked.maskedtensor.core.is_masked_tensor", stability="prototype"),
        *(Api(f"torch.masked.{name}", stability="prototype") for name in _MASKED_FUNCTIONS.split()),
        *(Api(f"torch.nested.{name}", stability="prototype") for name in _NESTED.split()),
        Api("torch.jagged", stability="prototype"),
        Api("torch.strided"),
        Api("torch.Tensor.is_nested"),
        Api("torch.Tensor.unbind"),
        Api("torch.nansum"),
        Api("torch.nanmean"),
        Api("torch.nanmedian"),
        Api("torch.where"),
        Api("torch.nn.functional.scaled_dot_product_attention"),
        Api("torch.nn.MultiheadAttention"),
        Api("torch.nn.TransformerEncoderLayer"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/masked.html",
        "https://docs.pytorch.org/docs/2.15/nested.html",
        "https://docs.pytorch.org/tutorials/unstable/maskedtensor_overview.html",
        "https://docs.pytorch.org/tutorials/unstable/nestedtensor.html",
    ),
)


@contextmanager
def _quiet() -> Iterator[None]:
    """Mute the prototype warnings of torch.masked and strided nested tensors.

    MaskedTensor warns on every construction, and every operation constructs
    a new one, so a single demo would print dozens of identical lines. The
    warning filters are restored on exit.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*prototype stage.*", category=UserWarning)
        warnings.filterwarnings("ignore", message=".*not recommended to create a MaskedTensor.*")
        # Unsupported ops warn before they raise; the demos report the error itself.
        warnings.filterwarnings("ignore", message=".*not implemented in __torch_dispatch__.*")
        yield


def _show(value: Any, digits: int = 3) -> str:
    """A MaskedTensor (or tensor) as one line, with "--" where the mask is False."""
    if isinstance(value, MaskedTensor):
        data, mask = value.get_data(), value.get_mask()
    else:
        data, mask = torch.as_tensor(value), None

    def fmt(x: torch.Tensor, m: torch.Tensor | None) -> Any:
        if x.ndim:
            return [fmt(x[i], None if m is None else m[i]) for i in range(x.shape[0])]
        if m is not None and not bool(m):
            return "--"
        if x.dtype == torch.bool:
            return bool(x)
        number = float(x)
        return round(number, digits) if number == number else float("nan")

    return str(fmt(data.detach(), None if mask is None else mask)).replace("'", "")


def _sample(rows: int, cols: int, keep: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    data = torch.randn(rows, cols, generator=g).mul(3).round()
    mask = torch.rand(rows, cols, generator=g) < keep
    return data, mask


# ---------------------------------------------------------------------------
# torch.masked
# ---------------------------------------------------------------------------


@demo("MaskedTensor: data plus a mask")
def masked_basics(keep: float = 0.6, seed: int = 0) -> dict[str, Any]:
    """Build a MaskedTensor, look inside it, and reduce it.

    A MaskedTensor is a tensor subclass holding two tensors of the same shape:
    the data and a boolean mask. True means "specified", False means "this
    element does not exist". Reductions skip the unspecified elements.
    """
    data, mask = _sample(3, 5, keep, seed)
    with _quiet():
        mt = masked_tensor(data, mask)
        # as_masked_tensor keeps autograd history (see the gradient demo);
        # masked_tensor makes a new leaf. Both copy data and mask.
        kept = as_masked_tensor(data, mask)
        copied = data[0, 0].item()
        data[0, 0] = 99.0
        return {
            "data": data,
            "mask": mask,
            "masked_tensor(data, mask)": _show(mt),
            "type": type(mt).__name__,
            # It is a real torch.Tensor subclass, so torch functions dispatch to it.
            "isinstance(mt, torch.Tensor)": isinstance(mt, torch.Tensor),
            "is_masked_tensor(mt), is_masked_tensor(data)": (
                torch.masked.is_masked_tensor(mt),
                torch.masked.is_masked_tensor(data),
            ),
            "mt.get_data()[0, 0] after data[0, 0] = 99": float(mt.get_data()[0, 0]),
            "value before the write": copied,
            "as_masked_tensor shares memory with data": kept.get_data().data_ptr()
            == data.data_ptr(),
            # to_tensor fills the holes with a value of your choice: the way
            # back to a plain tensor for code that does not know masks.
            "mt.to_tensor(0)": mt.to_tensor(0.0),
            "mt.sum()": _show(mt.sum()),
            "data.sum()  (counts the hidden values too)": float(data.sum()),
            "mt.sum(dim=1)": _show(mt.sum(dim=1)),
            "mt.mean(dim=1)": _show(mt.mean(dim=1)),
            "mt.amax(dim=0)": _show(mt.amax(dim=0)),
            # The mask of a reduction says which results had any input at all.
            "mt.sum(dim=1).get_mask()": mt.sum(dim=1).get_mask(),
        }


@demo("Reductions: MaskedTensor versus NaN tricks and nan* functions")
def masked_vs_nan_tricks(
    empty_row: bool = True,
    garbage_under_mask: bool = True,
    real_nan: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Per-row sum, mean and max of masked data, computed four ways.

    The common workarounds encode "missing" in the data itself: as NaN (then
    use nansum / nanmean), or by multiplying with the mask. Toggle the three
    situations that break them: a row with nothing in it, garbage (NaN or inf)
    stored under the mask, and a genuine NaN among the specified values.
    """
    data, mask = _sample(3, 5, 0.6, seed)
    mask[0, :3] = True
    if empty_row:
        mask[1] = False
    if garbage_under_mask:
        # Padding and failed reads often leave NaN or inf behind the mask.
        mask[2, 0] = False
        data[2, 0] = torch.nan
        mask[0, 4] = False
        data[0, 4] = torch.inf
    if real_nan:
        # A specified NaN is a real result (a 0/0 upstream), not a hole.
        data[0, 1] = torch.nan
    count = mask.sum(dim=1)
    nan_filled = torch.where(mask, data, torch.nan)
    rows: list[dict[str, Any]] = []
    with _quiet():
        mt = masked_tensor(data, mask)
        rows.append(
            {
                "method": "MaskedTensor",
                "sum": _show(mt.sum(dim=1)),
                "mean": _show(mt.mean(dim=1)),
                "max": _show(mt.amax(dim=1)),
            }
        )
    rows.append(
        {
            "method": "torch.masked.* on a plain tensor + mask",
            "sum": _show(torch.masked.sum(data, 1, mask=mask)),
            "mean": _show(torch.masked.mean(data, 1, mask=mask)),
            "max": _show(torch.masked.amax(data, 1, mask=mask)),
        }
    )
    rows.append(
        {
            # nan* functions ignore every NaN, the hidden ones and the real ones
            # alike. There is no torch.nanmax; amax would return the NaN.
            "method": "NaN fill + nansum / nanmean",
            "sum": _show(torch.nansum(nan_filled, dim=1)),
            "mean": _show(torch.nanmean(nan_filled, dim=1)),
            "max": _show(torch.where(mask, data, -torch.inf).amax(dim=1)),
        }
    )
    rows.append(
        {
            # data * mask looks like it zeroes the holes, but nan * 0 and
            # inf * 0 are both nan: garbage under the mask leaks through.
            "method": "multiply by mask, divide by count",
            "sum": _show((data * mask).sum(dim=1)),
            "mean": _show((data * mask).sum(dim=1) / count),
            "max": _show((data * mask).amax(dim=1)),
        }
    )
    return {
        "data": data,
        "mask": mask,
        "table": rows,
        "torch.nanmedian(nan_filled, dim=1)": _show(torch.nanmedian(nan_filled, dim=1).values),
        "specified values per row": count,
    }


@demo("Every function in torch.masked")
def masked_functions(dim: int = 1) -> list[dict[str, Any]]:
    """Run each torch.masked function on a plain tensor with `mask=`, along `dim`.

    These functions take ordinary tensors and return ordinary tensors. Row 1
    is fully masked: what the function returns there is its identity value
    (0 for sum, -inf for amax...) or NaN, and nothing marks it as empty. That
    is the difference from a MaskedTensor reduction, whose result is masked.
    """
    data = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [0.5, -1.0, 2.0, 9.0]])
    mask = torch.tensor(
        [[True, False, True, True], [False, False, False, False], [True, True, False, True]]
    )
    if dim == 0:
        data, mask = data.T.contiguous(), mask.T.contiguous()
    m = torch.masked
    calls = {
        "sum": lambda: m.sum(data, dim, mask=mask),
        "mean": lambda: m.mean(data, dim, mask=mask),
        "amax": lambda: m.amax(data, dim, mask=mask),
        "amin": lambda: m.amin(data, dim, mask=mask),
        "prod": lambda: m.prod(data, dim, mask=mask),
        # std and var default to the unbiased estimate (divide by count - 1).
        "std": lambda: m.std(data, dim, mask=mask),
        "var": lambda: m.var(data, dim, mask=mask),
        "median": lambda: m.median(data, dim, mask=mask),
        # argmax/argmin return a float tensor, and 0 for an empty row.
        "argmax": lambda: m.argmax(data, dim, mask=mask),
        "argmin": lambda: m.argmin(data, dim, mask=mask),
        "norm (ord=2)": lambda: m.norm(data, 2.0, dim, mask=mask),
        "logsumexp": lambda: m.logsumexp(data, dim, mask=mask),
        # The normalizations keep the shape: masked positions get 0
        # (softmax) or -inf (log_softmax), so they add nothing to the total.
        "softmax": lambda: m.softmax(data, dim, mask=mask),
        "log_softmax": lambda: m.log_softmax(data, dim, mask=mask),
        "softmin": lambda: m.softmin(data, dim, mask=mask),
        "normalize (ord=2)": lambda: m.normalize(data, 2.0, dim, mask=mask),
        # Scans carry the running value through masked positions.
        "cumsum": lambda: m.cumsum(data, dim, mask=mask),
        "cumprod": lambda: m.cumprod(data, dim, mask=mask),
        # logaddexp is elementwise; it takes one mask per operand.
        "logaddexp(data, data)": lambda: m.logaddexp(data, data, input_mask=mask, other_mask=mask),
    }
    rows = []
    for name, call in calls.items():
        result = call()
        empty = result.select(1 - dim, 1) if result.ndim == 2 else result[1]
        rows.append(
            {
                "function": f"torch.masked.{name}",
                "result shape": tuple(result.shape),
                "result dtype": str(result.dtype).removeprefix("torch."),
                "result": _show(result),
                "fully masked slice gives": _show(empty),
            }
        )
    return rows


@demo("Operations and the mask-matching rule")
def masked_operations() -> dict[str, Any]:
    """Unary ops keep the mask; binary ops between MaskedTensors need equal masks.

    The rule is deliberately strict: if the masks differ there is no single
    obvious answer (union? intersection?), so PyTorch raises instead of
    guessing. Views apply to data and mask together.
    """
    data = torch.tensor([[1.0, -4.0, 9.0], [16.0, 0.25, -1.0]])
    mask = torch.tensor([[True, False, True], [True, True, False]])
    out: dict[str, Any] = {}
    with _quiet():
        a = masked_tensor(data, mask)
        # An equal mask in a different tensor object is fine; only values count.
        b = masked_tensor(data * 10, mask.clone())
        out |= {
            "a": _show(a),
            # sqrt(-4) would be nan, but that element is masked, so nothing shows.
            "a.sqrt()": _show(a.sqrt()),
            "torch.exp(a)": _show(torch.exp(a), 1),
            "a + b  (equal masks)": _show(a + b),
            "a > 1  (comparison: a masked bool tensor)": _show(a > 1),
            "a * 2  (a Python scalar)": _show(a * 2),
            # A plain tensor operand is accepted and takes a's mask.
            "a + torch.ones(2, 3)": _show(a + torch.ones(2, 3)),
            "a.select(0, 0)": _show(a.select(0, 0)),
            "a.t()": _show(a.t()),
            "a.reshape(3, 2)": _show(a.reshape(3, 2)),
        }
        try:
            a + masked_tensor(data, ~mask)
        except ValueError as err:
            out["a + masked_tensor(data, ~mask)"] = "ValueError: " + str(err).split(".")[0]
        c = masked_tensor(data.clone(), mask)
        c.mul_(b)
        out["c.mul_(b)  (in place)"] = _show(c)
        # Reductions documented for MaskedTensor that fail in this build:
        for name, call in {
            "a.norm()": lambda: a.norm(),
            "torch.median(a)": lambda: torch.median(a),
        }.items():
            try:
                out[name] = _show(call())
            except (TypeError, RuntimeError) as err:
                out[name] = f"{type(err).__name__}: " + str(err).splitlines()[0][:90]
        # The torch.masked function accepts a MaskedTensor as well.
        out["torch.masked.norm(a, 2.0, 1)"] = _show(torch.masked.norm(a, 2.0, 1))
    return out


@demo("Gradients that are truly masked")
def masked_gradients(threshold: float = 0.0) -> dict[str, Any]:
    """`torch.where` hides a branch in the forward pass but not in the backward pass.

    y = where(x < threshold, exp(x), 1). For large x, exp(x) overflows to inf
    in the branch that was not chosen. Its gradient is 0 * inf = nan, and the
    nan lands in x.grad. With MaskedTensor the unused branch has no elements
    there, so no gradient is computed for them at all.
    """
    values = [-10.0, -5.0, 0.0, 5.0, 10.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    x = torch.tensor(values, requires_grad=True)
    take_exp = x.detach() < threshold
    y = torch.where(take_exp, torch.exp(x), torch.ones_like(x))
    y.sum().backward()

    with _quiet():
        # Each branch is a MaskedTensor whose mask says where it is used.
        mx = masked_tensor(x.detach().clone(), take_exp, requires_grad=True)
        ones = masked_tensor(torch.ones(len(values)), ~take_exp, requires_grad=True)
        my = torch.where(take_exp, torch.exp(mx), ones)
        my.sum().backward()

        # The same difference for a mean: 0 ("no effect") versus -- ("no element").
        d = torch.tensor([1.0, 2.0, 3.0, 4.0])
        keep = torch.tensor([True, False, True, False])
        md = masked_tensor(d, keep, requires_grad=True)
        md.mean().backward()
        plain = d.clone().requires_grad_()
        (torch.where(keep, plain, 0.0).sum() / keep.sum()).backward()

        # as_masked_tensor keeps the link to a tensor that requires grad, so
        # the gradient reaches it; the gradient is itself a MaskedTensor.
        leaf = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        as_masked_tensor(leaf, torch.tensor([True, False, True])).sum().backward()
        return {
            "x": x.detach(),
            "branch taken: exp(x) where": take_exp,
            "plain where: x.grad": x.grad,
            "nan entries in x.grad": int(x.grad.isnan().sum()),
            "MaskedTensor: grad of the exp branch": _show(mx.grad, 5),
            "MaskedTensor: grad of the ones branch": _show(ones.grad),
            "mean of [1, --, 3, --]: plain grad": plain.grad,
            "mean of [1, --, 3, --]: MaskedTensor grad": _show(md.grad),
            "as_masked_tensor: grad reaching the plain leaf": _show(leaf.grad),
            "type(leaf.grad)": type(leaf.grad).__name__,
        }


# ---------------------------------------------------------------------------
# torch.nested
# ---------------------------------------------------------------------------


def _ragged(lengths: list[int], features: int, seed: int = 0) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(n, features, generator=g) for n in lengths]


@demo("Building nested tensors: layouts and constructors")
def nested_construction(lengths: tuple[int, ...] = (3, 5, 2), features: int = 4) -> dict[str, Any]:
    """Three sequences of different length as one tensor, built four ways.

    The jagged layout ("NJT") stores all rows back to back in one `values`
    tensor plus an `offsets` vector saying where each sequence starts. It
    allows one ragged dimension and is the layout the docs recommend.
    The older strided layout allows several ragged dimensions but supports
    fewer operations and warns that it is a prototype.
    """
    seqs = _ragged(list(lengths), features)
    nested = torch.nested
    # nested_tensor copies the list into one packed buffer.
    nt = nested.nested_tensor(seqs, layout=torch.jagged)
    out: dict[str, Any] = {
        "lengths": list(lengths),
        "nt.shape  (j1 is the symbolic ragged size)": str(nt.shape),
        "nt.layout, nt.is_nested": (str(nt.layout), nt.is_nested),
        "nt.values().shape  (rows packed back to back)": tuple(nt.values().shape),
        "nt.offsets()": nt.offsets(),
        "nt.dim()": nt.dim(),
        # unbind returns views of the packed buffer, one per sequence.
        "shapes from nt.unbind()": [tuple(t.shape) for t in nt.unbind()],
        "unbind()[0] is a view of values()": nt.unbind()[0].data_ptr() == nt.values().data_ptr(),
        "nested_tensor copied the inputs": nt.values().data_ptr() != seqs[0].data_ptr(),
    }

    # From the packed parts directly: values and offsets, no copy.
    values = torch.cat(seqs)
    offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
    from_parts = nested.nested_tensor_from_jagged(values, offsets=offsets)
    out["nested_tensor_from_jagged shares values"] = (
        from_parts.values().data_ptr() == values.data_ptr()
    )
    # offsets and lengths together describe a tensor with holes: each
    # sequence starts at its offset but uses only `lengths` rows of it.
    holes = nested.nested_tensor_from_jagged(
        torch.arange(12.0).reshape(6, 2),
        offsets=torch.tensor([0, 2, 3, 6]),
        lengths=torch.tensor([1, 1, 2]),
    )
    out["with holes: offsets [0, 2, 3, 6], lengths [1, 1, 2]"] = [
        t.tolist() for t in holes.unbind()
    ]
    try:
        nested.to_padded_tensor(holes, 0.0)
    except RuntimeError as err:
        out["to_padded_tensor(with holes)"] = "RuntimeError: " + str(err)

    # as_nested_tensor on a dense tensor treats dim 0 as the batch and reuses
    # its memory: every "sequence" has the same length.
    dense = torch.randn(2, 3)
    as_nt = nested.as_nested_tensor(dense, layout=torch.jagged)
    out["as_nested_tensor(dense (2, 3)).shape"] = str(as_nt.shape)
    out["as_nested_tensor(dense) shares memory"] = as_nt.values().data_ptr() == dense.data_ptr()

    with _quiet():
        strided = nested.nested_tensor(seqs)
        two_ragged = nested.nested_tensor([torch.zeros(2, 3), torch.zeros(4, 5)])
    out["default layout"] = str(strided.layout)
    try:
        out["strided.shape"] = str(strided.shape)
    except RuntimeError as err:
        # A strided nested tensor has no single shape to report, only sizes.
        out["strided.shape"] = "RuntimeError: " + str(err)[:60]
    out["strided.size(0)"] = strided.size(0)
    out["strided layout, two ragged dims: shapes"] = [tuple(t.shape) for t in two_ragged.unbind()]
    for name, call in {
        "jagged layout, two ragged dims": lambda: nested.nested_tensor(
            [torch.zeros(2, 3), torch.zeros(4, 5)], layout=torch.jagged
        ),
        "components of different dim": lambda: nested.nested_tensor(
            [torch.zeros(2, 3), torch.zeros(1, 2, 3)], layout=torch.jagged
        ),
    }.items():
        try:
            call()
            out[name] = "ok"
        except RuntimeError as err:
            out[name] = "RuntimeError: " + str(err).split(".")[0]
    return out


@demo("To and from padding: to_padded_tensor, narrow, masked_select")
def padded_conversions(padding: float = -1.0, seed: int = 0) -> dict[str, Any]:
    """Convert between a padded dense batch and a nested tensor, both ways.

    `to_padded_tensor` always copies (the layouts differ in memory).
    `narrow` goes the other way without copying: it lays a jagged view over
    the padded tensor, which is non-contiguous until you call `.contiguous()`.
    """
    nested = torch.nested
    seqs = [torch.arange(1.0, 7.0).reshape(3, 2), torch.arange(7.0, 9.0).reshape(1, 2)]
    nt = nested.nested_tensor(seqs, layout=torch.jagged)
    padded = nested.to_padded_tensor(nt, padding)
    # output_size pads further. For the jagged layout only its ragged entry
    # is used in this build: the feature dim stays 2 although 3 was asked.
    bigger = nested.to_padded_tensor(nt, padding, output_size=(2, 4, 3))
    with _quiet():
        strided = nested.nested_tensor(seqs)
    bigger_strided = nested.to_padded_tensor(strided, padding, output_size=(2, 4, 3))
    # A too-small output_size raises for the strided layout but silently
    # truncates for the jagged layout in this build.
    truncated = nested.to_padded_tensor(nt, padding, output_size=(2, 2, 2))
    try:
        nested.to_padded_tensor(strided, padding, output_size=(2, 2, 2))
        strided_small = "ok"
    except RuntimeError as err:
        strided_small = "RuntimeError: " + str(err)

    g = torch.Generator().manual_seed(seed)
    batch = torch.randn(3, 5, 2, generator=g)
    lengths = torch.tensor([3, 2, 5])
    view = nested.narrow(batch, 1, 0, lengths, layout=torch.jagged)
    batch[0, 0, 0] = 100.0  # written after narrow: the view sees it
    packed = view.contiguous()

    # masked_select keeps the True elements of each row: a natural source of
    # ragged data (e.g. the tokens of each sentence that pass a filter).
    scores = torch.arange(12.0).reshape(3, 4)
    picked = nested.masked_select(scores, scores % 3 == 0)
    return {
        "to_padded_tensor(nt, padding)": padded,
        "jagged: output_size=(2, 4, 3) gives shape": tuple(bigger.shape),
        "strided: output_size=(2, 4, 3) gives shape": tuple(bigger_strided.shape),
        "jagged: output_size=(2, 2, 2) (too small)": truncated,
        "strided: output_size=(2, 2, 2) (too small)": strided_small,
        "narrow(batch (3, 5, 2), dim=1, lengths=[3, 2, 5]).shape": str(view.shape),
        "narrow result is contiguous": view.is_contiguous(),
        "view sees a later write to batch": float(view.unbind()[0][0, 0]),
        "after .contiguous(): values().shape": tuple(packed.values().shape),
        "masked_select(arange(12).reshape(3, 4), x % 3 == 0)": [
            t.tolist() for t in picked.unbind()
        ],
        "masked_select result layout": str(picked.layout),
    }


@demo("Operations on jagged nested tensors")
def nested_operations(features: int = 4, seed: int = 0) -> dict[str, Any]:
    """Which everyday operations work on an NJT, and the ragged-structure rule.

    Pointwise ops and layers that act on the last dimension just work, because
    they run on the packed `values`. Reductions over the ragged dimension
    are per sequence and ignore padding by construction.
    """
    lengths = [3, 5, 2]
    seqs = _ragged(lengths, features, seed)
    nested = torch.nested
    nt = nested.nested_tensor(seqs, layout=torch.jagged)
    linear = nn.Linear(features, 6)
    padded = nested.to_padded_tensor(nt, 0.0)
    # The padded mean must divide by the true length, not by the padded one.
    true_mean = padded.sum(dim=1) / torch.tensor(lengths)[:, None]
    softmaxed = torch.softmax(nt, dim=1)
    out: dict[str, Any] = {
        "nt.sin().shape": str(nt.sin().shape),
        "nn.Linear(4, 6)(nt).shape": str(linear(nt).shape),
        "nt.sum(dim=-1).shape": str(nt.sum(dim=-1).shape),
        "nt.mean(dim=1)  (over the ragged dim)": nt.mean(dim=1),
        "equals padded.sum(1) / lengths": bool(torch.allclose(nt.mean(dim=1), true_mean)),
        "padded.mean(dim=1) is wrong for short rows": bool(
            not torch.allclose(padded.mean(dim=1), true_mean)
        ),
        "softmax over the ragged dim: each sequence sums to 1": [
            round(float(t.sum(dim=0)[0]), 5) for t in softmaxed.unbind()
        ],
        "torch.cat([nt, nt], dim=2).shape": str(torch.cat([nt, nt], dim=2).shape),
        "nt.transpose(1, 2).shape": str(nt.transpose(1, 2).shape),
    }
    try:
        nt.sum(dim=0)
    except RuntimeError as err:
        out["nt.sum(dim=0)"] = "RuntimeError: " + str(err).split(".")[0]
    # Two NJTs are compatible only if they share the very same offsets tensor.
    twin = nested.nested_tensor(seqs, layout=torch.jagged)
    try:
        nt + twin
    except RuntimeError as err:
        out["nt + nested_tensor(same seqs)"] = "RuntimeError: " + str(err)
    # The documented workaround: build the second one on nt's offsets.
    partner = nested.nested_tensor_from_jagged(torch.ones_like(nt.values()), offsets=nt.offsets())
    out["nt + nested_tensor_from_jagged(..., offsets=nt.offsets())"] = str((nt + partner).shape)
    return out


@demo("Ragged batch versus padding: memory and wasted compute")
def padding_cost(
    batch: int = 32, mean_length: int = 40, max_length: int = 256, features: int = 64, seed: int = 0
) -> dict[str, Any]:
    """How much of a padded batch is padding, for a long-tailed length distribution.

    Real sequence lengths are skewed: most are short, a few are long, and the
    longest one sets the padded width for everybody. Linear layers cost
    tokens x features^2; attention costs length^2 per sequence. The timing
    runs one linear layer both ways and is noisy; it is reported, not asserted.
    """
    g = torch.Generator().manual_seed(seed)
    # Exponential lengths: a long tail, clipped to [1, max_length].
    draws = torch.empty(batch).exponential_(1 / mean_length, generator=g)
    lengths = draws.ceil().clamp(1, max_length).long()
    longest = int(lengths.max())
    tokens = int(lengths.sum())
    seqs = [torch.randn(int(n), features, generator=g) for n in lengths]

    nt = torch.nested.nested_tensor(seqs, layout=torch.jagged)
    padded = torch.nested.to_padded_tensor(nt, 0.0)
    nested_bytes = nt.values().nbytes + nt.offsets().nbytes
    padded_bytes = padded.nbytes
    # A boolean key-padding mask is extra memory the nested version never needs.
    mask_bytes = batch * longest

    linear = nn.Linear(features, features)
    with torch.no_grad():

        def run(x: torch.Tensor) -> float:
            start = time.perf_counter()
            for _ in range(3):
                linear(x)
            return (time.perf_counter() - start) / 3

        run(nt), run(padded)  # warm-up
        nested_seconds, padded_seconds = run(nt), run(padded)

    attention_nested = int((lengths.double() ** 2).sum())
    attention_padded = batch * longest**2
    return {
        "lengths": lengths,
        "costs": {
            "elements stored": (tokens * features, batch * longest * features),
            "linear-layer multiply-adds": (tokens * features**2, batch * longest * features**2),
            "attention score entries": (attention_nested, attention_padded),
        },
        "longest sequence (padded width)": longest,
        "real tokens": tokens,
        "padded slots": batch * longest,
        "share of padded batch that is padding": round(1 - tokens / (batch * longest), 3),
        "bytes: nested (values + offsets)": nested_bytes,
        "bytes: padded (+ bool mask)": (padded_bytes, mask_bytes),
        "attention work, padded / nested": round(attention_padded / attention_nested, 1),
        "Linear time, nested (ms, noisy)": round(1000 * nested_seconds, 3),
        "Linear time, padded (ms, noisy)": round(1000 * padded_seconds, 3),
    }


@demo("Attention over a ragged batch")
def nested_attention(
    lengths: tuple[int, ...] = (3, 5, 2), embed: int = 8, heads: int = 2
) -> dict[str, Any]:
    """Self-attention without padding: SDPA on an NJT, and MultiheadAttention's fast path.

    With padding, every attention call needs a key-padding mask, and padded
    queries still produce (garbage) outputs. With a nested batch each sequence
    attends only to itself, so no mask exists to get wrong.
    """
    seqs = _ragged(list(lengths), embed, seed=1)
    nested = torch.nested
    nt = nested.nested_tensor(seqs, layout=torch.jagged)
    head_dim = embed // heads
    # SDPA wants (batch, heads, length, head_dim): split the features into
    # heads, then move the head dim in front of the ragged one.
    q = nt.unflatten(-1, [heads, head_dim]).transpose(1, 2)
    with _quiet():
        attended = F.scaled_dot_product_attention(q, q, q)
    merged = attended.transpose(1, 2).flatten(-2)

    def one_by_one(s: torch.Tensor) -> torch.Tensor:
        h = s.unflatten(-1, [heads, head_dim]).transpose(0, 1)
        return F.scaled_dot_product_attention(h, h, h).transpose(0, 1).flatten(-2)

    out: dict[str, Any] = {
        "q.shape": str(q.shape),
        "SDPA output shape": str(merged.shape),
        "equals attention run per sequence": all(
            torch.allclose(one_by_one(s), r, atol=1e-6)
            for s, r in zip(seqs, merged.unbind(), strict=True)
        ),
    }

    mha = nn.MultiheadAttention(embed, heads, batch_first=True)
    with _quiet():
        strided = nested.nested_tensor(seqs)
    padded = nested.to_padded_tensor(nt, 0.0)
    pad_mask = torch.arange(padded.shape[1])[None, :] >= torch.tensor(lengths)[:, None]
    # MultiheadAttention accepts nested input only on its inference fast path:
    # eval mode, no autograd, strided layout.
    mha.eval()
    with torch.no_grad():
        try:
            nested_out, _ = mha(strided, strided, strided, need_weights=False)
        except AssertionError as err:
            # The fast path has more conditions, e.g. an even number of heads.
            out["MHA fast path, strided NT"] = "AssertionError: " + str(err).split(". ")[-1]
            return out
        padded_out, _ = mha(padded, padded, padded, key_padding_mask=pad_mask, need_weights=False)
        out["MHA fast path, strided NT: output shapes"] = [
            tuple(t.shape) for t in nested_out.unbind()
        ]
        out["equals padded input + key_padding_mask"] = all(
            torch.allclose(a, b[: a.shape[0]], atol=1e-5)
            for a, b in zip(nested_out.unbind(), padded_out, strict=True)
        )
        encoder = nn.TransformerEncoderLayer(embed, heads, dim_feedforward=16, batch_first=True)
        encoder.eval()
        out["TransformerEncoderLayer(strided NT) stays nested"] = encoder(strided).is_nested
    for name, (train, x) in {
        "MHA in train mode, strided NT": (True, strided),
        "MHA in eval mode, jagged NT": (False, nt),
    }.items():
        mha.train(train)
        try:
            with torch.no_grad():
                mha(x, x, x, need_weights=False)
            out[name] = "ok"
        except AssertionError as err:
            out[name] = "AssertionError: " + str(err).split(". ")[-1]
    return out
