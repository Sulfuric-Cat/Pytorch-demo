"""core/01 · Tensor creation, dtypes and devices.

A tensor is a typed, shaped block of numbers that lives on one device. Almost
every bug a newcomer meets is one of those three being different from what they
assumed, so this topic makes each of them visible before anything else.

Docs: https://docs.pytorch.org/docs/stable/torch.html#creation-ops
      https://docs.pytorch.org/docs/stable/tensor_attributes.html
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from torch_tour.env import pick_device
from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/01",
    title="Tensor creation, dtypes and devices",
    summary=(
        "How tensors are made, what a dtype costs and loses, how mixed dtypes are "
        "promoted, and how to place tensors on whatever device this machine has."
    ),
    apis=(
        Api("torch.tensor"),
        Api("torch.as_tensor"),
        Api("torch.from_numpy"),
        Api("torch.frombuffer"),
        Api("torch.zeros"),
        Api("torch.ones"),
        Api("torch.full"),
        Api("torch.empty"),
        Api("torch.arange"),
        Api("torch.linspace"),
        Api("torch.logspace"),
        Api("torch.eye"),
        Api("torch.zeros_like"),
        Api("torch.rand"),
        Api("torch.randn"),
        Api("torch.randint"),
        Api("torch.complex"),
        Api("torch.polar"),
        Api("torch.is_tensor"),
        Api("torch.numel"),
        Api("torch.Tensor"),
        Api("torch.Tensor.new_zeros"),
        Api("torch.dtype"),
        Api("torch.finfo", url="https://docs.pytorch.org/docs/2.15/type_info.html#torch.finfo"),
        Api("torch.iinfo", url="https://docs.pytorch.org/docs/2.15/type_info.html#torch.iinfo"),
        Api("torch.promote_types"),
        Api("torch.result_type"),
        Api("torch.can_cast"),
        Api("torch.set_default_dtype"),
        Api("torch.get_default_dtype"),
        Api("torch.set_printoptions"),
        Api("torch.device"),
        Api("torch.layout"),
        Api("torch.Size"),
        Api("torch.Tensor.to"),
        Api("torch.accelerator.is_available"),
        Api("torch.accelerator.current_accelerator"),
        Api("torch.accelerator.device_count"),
        Api("torch.accelerator.synchronize"),
        Api("torch.get_device_module"),
        Api("torch.set_default_device"),
        Api("torch.empty_like"),
        Api("torch.full_like"),
        Api("torch.ones_like"),
        Api("torch.empty_strided"),
        Api("torch.empty_permuted"),
        Api("torch.asarray"),
        Api("torch.scalar_tensor"),
        Api("torch.from_file"),
        Api("torch.get_default_device"),
        Api("torch.is_floating_point"),
        Api("torch.is_complex"),
        Api("torch.is_signed"),
        Api("torch.is_nonzero"),
        Api("torch.is_same_size"),
        Api("torch.is_inference"),
        Api("torch.is_storage"),
        Api("torch.typename"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/stable/tensors.html",
        "https://docs.pytorch.org/docs/stable/tensor_attributes.html",
        "https://docs.pytorch.org/docs/stable/type_info.html",
        "https://docs.pytorch.org/docs/stable/size.html",
        "https://docs.pytorch.org/docs/stable/meta.html",
        "https://docs.pytorch.org/docs/stable/accelerator.html",
    ),
)

# The dtypes worth knowing by name. Quantized dtypes (quint8, qint8) are left
# out on purpose: they are deprecated in favor of torchao (see docs/coverage.md).
DTYPES: tuple[torch.dtype, ...] = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.complex64,
    torch.complex128,
)


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


@demo("Creation ops")
def creation_gallery(n: int = 5, seed: int = 0) -> dict[str, torch.Tensor]:
    """One tensor per family of creation function, all of size about `n`."""
    # A local generator makes the result reproducible without touching global state.
    g = torch.Generator().manual_seed(seed)
    base = torch.arange(n * n, dtype=torch.float32).reshape(n, n)
    return {
        # --- from a shape and a fill rule ---
        "zeros(n, n)": torch.zeros(n, n),
        "ones(n, n)": torch.ones(n, n),
        "full((n, n), 7.0)": torch.full((n, n), 7.0),
        "eye(n)": torch.eye(n),
        # --- from a range ---
        # arange excludes the end, like Python's range; linspace includes it.
        "arange(0, n)": torch.arange(0, n),
        "linspace(0, 1, n)": torch.linspace(0, 1, n),
        "logspace(0, 3, n)": torch.logspace(0, 3, n),
        # --- random ---
        "rand(n, n)  uniform [0, 1)": torch.rand(n, n, generator=g),
        "randn(n, n)  normal": torch.randn(n, n, generator=g),
        "randint(0, 10, (n, n))": torch.randint(0, 10, (n, n), generator=g),
        # --- from another tensor: same dtype and device unless you say otherwise ---
        "zeros_like(base)": torch.zeros_like(base),
        "base.new_zeros(2, n)": base.new_zeros(2, n),
        "base.tril()": base.tril(),
        # --- complex, from two real tensors ---
        "complex(re, im).abs()": torch.complex(
            torch.ones(n), torch.arange(n, dtype=torch.float32)
        ).abs(),
        "polar(r, theta).real": torch.polar(torch.ones(n), torch.linspace(0, torch.pi, n)).real,
    }


@demo("Copy or share? tensor, as_tensor, from_numpy, frombuffer")
def copy_or_share() -> list[dict[str, Any]]:
    """Which constructors copy their input, shown by changing the input afterwards.

    Sharing memory avoids a copy, but then a write on either side shows up on
    the other. Knowing which call does which prevents silent data corruption.
    """
    rows = []

    def check(call: str, make, source: Any) -> None:
        t = make(source)
        before = t[0].item()
        source[0] = 99  # mutate the original after the tensor was created
        rows.append(
            {
                "call": call,
                "shares memory": t[0].item() == 99,
                "value before": before,
                "value after": t[0].item(),
            }
        )

    array = lambda: np.array([1, 2, 3])  # noqa: E731  (a fresh source for each check)

    # torch.tensor always copies.
    check("torch.tensor(ndarray)", torch.tensor, array())
    # as_tensor shares when the dtype and device already match...
    check("torch.as_tensor(ndarray)", torch.as_tensor, array())
    # ...and must copy when they do not.
    to_float = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
    check("torch.as_tensor(ndarray, dtype=float32)", to_float, array())
    # from_numpy always shares.
    check("torch.from_numpy(ndarray)", torch.from_numpy, array())
    # frombuffer shares any object with the buffer protocol.
    from_bytes = lambda b: torch.frombuffer(b, dtype=torch.uint8)  # noqa: E731
    check("torch.frombuffer(bytearray, dtype=uint8)", from_bytes, bytearray([1, 2, 3]))
    # Python lists are always copied.
    check("torch.tensor(list)", torch.tensor, [1, 2, 3])
    return rows


@demo("What each dtype costs and can represent")
def dtype_table() -> list[dict[str, Any]]:
    """Size and numeric limits of every dtype, from torch.finfo and torch.iinfo."""
    rows = []
    for dtype in DTYPES:
        row: dict[str, Any] = {
            "dtype": _name(dtype),
            "bytes": torch.empty((), dtype=dtype).element_size(),
            "kind": "complex"
            if dtype.is_complex
            else "float"
            if dtype.is_floating_point
            else "bool"
            if dtype == torch.bool
            else "integer",
        }
        if dtype.is_floating_point or dtype.is_complex:
            # For complex dtypes finfo describes each of the two float components.
            info = torch.finfo(dtype)
            row |= {
                "min": info.min,
                "max": info.max,
                "eps": info.eps,
                "decimal digits": round(float(-np.log10(info.eps)), 1),
            }
        elif dtype != torch.bool:
            ii = torch.iinfo(dtype)
            row |= {"min": ii.min, "max": ii.max, "eps": None, "decimal digits": None}
        else:
            row |= {"min": 0, "max": 1, "eps": None, "decimal digits": None}
        rows.append(row)
    return rows


@demo("Type promotion: what dtype comes out when two go in")
def promotion_matrix() -> dict[str, Any]:
    """torch.promote_types for every pair of dtypes, plus the rules for Python scalars."""
    names = [_name(d) for d in DTYPES]
    matrix = [[_name(torch.promote_types(a, b)) for b in DTYPES] for a in DTYPES]

    i32 = torch.ones(2, dtype=torch.int32)
    f16 = torch.ones(2, dtype=torch.float16)
    scalars = {
        # A Python scalar never widens a tensor of the same kind: this is why
        # `x * 2.0` keeps a float16 tensor at float16.
        "int32 tensor + 1 (python int)": _name(torch.result_type(i32, 1)),
        "float16 tensor * 2.0 (python float)": _name(torch.result_type(f16, 2.0)),
        # A scalar of a higher kind (float over int) does change the kind, and
        # the result takes the default float dtype.
        "int32 tensor + 1.5 (python float)": _name(torch.result_type(i32, 1.5)),
        "int32 tensor + 1j (python complex)": _name(torch.result_type(i32, 1j)),
        # Two tensors promote by dtype alone.
        "int32 tensor + float16 tensor": _name(torch.result_type(i32, f16)),
    }
    f32, f64, c64 = torch.float32, torch.float64, torch.complex64
    casts = {
        # Not allowed: the fraction would be lost.
        "can_cast(float32 -> int32)": torch.can_cast(f32, torch.int32),
        "can_cast(int32 -> float32)": torch.can_cast(torch.int32, f32),
        # Allowed although lossy: casting within one kind is always permitted.
        "can_cast(float64 -> float32)": torch.can_cast(f64, f32),
        "can_cast(complex64 -> float32)": torch.can_cast(c64, f32),
    }
    return {"names": names, "matrix": matrix, "scalars": scalars, "casts": casts}


@demo("Precision: the same number in different dtypes")
def precision_loss(value: float = 16777217.0) -> list[dict[str, Any]]:
    """Store `value` in each dtype and report what comes back.

    The default, 2**24 + 1, is the first integer float32 cannot represent, which
    is why large counters and indices must not be kept in float32.
    """
    rows = []
    for dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.int8,
        torch.int32,
        torch.int64,
    ):
        # Integer dtypes wrap around on overflow instead of raising, so the cast
        # goes through float64 -> int64 -> dtype to show the wrapped value.
        if dtype.is_floating_point:
            stored = torch.tensor(value, dtype=torch.float64).to(dtype)
        else:
            stored = torch.tensor(int(value), dtype=torch.int64).to(dtype)
        back = stored.to(torch.float64).item()
        rows.append(
            {
                "dtype": _name(dtype),
                "stored": back,
                "absolute error": abs(back - value),
                "exact": back == value,
            }
        )
    return rows


@demo("The default dtype")
def default_dtype() -> dict[str, str]:
    """What dtype Python numbers become, and how set_default_dtype changes it."""
    saved = torch.get_default_dtype()
    try:
        out = {
            "default": _name(saved),
            # A Python float takes the default float dtype.
            "tensor(1.5)": _name(torch.tensor(1.5).dtype),
            # A Python int is always int64, whatever the default is.
            "tensor(1)": _name(torch.tensor(1).dtype),
            "tensor(True)": _name(torch.tensor(True).dtype),
            # Complex follows the float default: float32 -> complex64.
            "tensor(1 + 2j)": _name(torch.tensor(1 + 2j).dtype),
            "arange(3)": _name(torch.arange(3).dtype),
            "arange(3.0)": _name(torch.arange(3.0).dtype),
            # NumPy arrays keep their own dtype.
            "tensor(np.float64 array)": _name(torch.tensor(np.zeros(2)).dtype),
        }
        torch.set_default_dtype(torch.float64)
        out["after set_default_dtype(float64): tensor(1.5)"] = _name(torch.tensor(1.5).dtype)
        out["after set_default_dtype(float64): tensor(1 + 2j)"] = _name(torch.tensor(1 + 2j).dtype)
    finally:
        # The default is process-wide state. Restoring it keeps this demo from
        # changing every other notebook cell that runs afterwards.
        torch.set_default_dtype(saved)
    return out


@demo("Shape, size and the other tensor attributes")
def tensor_attributes(rows: int = 3, cols: int = 4) -> dict[str, Any]:
    """Everything a tensor knows about itself."""
    t = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
    size = t.shape  # the same object as t.size()
    return {
        "is_tensor(t)": torch.is_tensor(t),
        "t.shape": tuple(size),
        "type(t.shape)": type(size).__name__,
        "isinstance(t.shape, tuple)": isinstance(size, tuple),  # torch.Size is a tuple subclass
        "t.shape.numel()": size.numel(),
        "t.ndim": t.ndim,
        "torch.numel(t)": torch.numel(t),
        "t.element_size()": t.element_size(),
        "t.nbytes": t.nbytes,
        "t.dtype": _name(t.dtype),
        "t.device": str(t.device),
        "t.layout": str(t.layout),  # torch.strided for dense tensors; sparse layouts are in core/10
        "t.requires_grad": t.requires_grad,
        "t.is_leaf": t.is_leaf,
        "len(t)": len(t),  # size of the first dimension only
        "t[0].shape": tuple(t[0].shape),
        # A 0-dimensional tensor has the empty shape.
        "scalar.shape": tuple(torch.tensor(3.14).shape),
    }


@demo("Devices: where tensors live")
def device_report() -> dict[str, Any]:
    """What devices this machine offers, asked through the device-agnostic API."""
    has_acc = torch.accelerator.is_available()
    acc = torch.accelerator.current_accelerator() if has_acc else None
    device = pick_device()
    t = torch.zeros(2, device=device)
    try:
        # Factory functions create on the default device when none is given.
        # It is process-wide state, so it is set back straight away.
        torch.set_default_device(device)
        default_placement = str(torch.zeros(2).device)
    finally:
        torch.set_default_device("cpu")
    gpu1 = torch.device("cuda:1")
    return {
        "torch.accelerator.is_available()": has_acc,
        "torch.accelerator.current_accelerator()": str(acc),
        "torch.accelerator.device_count()": torch.accelerator.device_count(),
        "device picked for demos": str(device),
        "torch.zeros(2, device=device).device": str(t.device),
        "after set_default_device(device): torch.zeros(2).device": default_placement,
        "t.is_cuda": t.is_cuda,
        # The module that implements a device, e.g. torch.cuda or torch.cpu.
        "torch.get_device_module(device)": torch.get_device_module(device).__name__,
        # A torch.device is a (type, index) pair; the index is optional.
        # Building a device object needs no GPU; only placing a tensor on it does.
        "torch.device('cuda:1')": repr(gpu1),
        "torch.device('cuda', 1) == torch.device('cuda:1')": torch.device("cuda", 1) == gpu1,
        "built with CUDA": torch.backends.cuda.is_built(),
        "built with MPS": torch.backends.mps.is_built(),
    }


@demo("Moving tensors between devices")
def device_roundtrip(megabytes: int = 16, device: str = "auto") -> dict[str, Any]:
    """Time a copy to the chosen device and back.

    On a CPU-only machine source and target are the same device, and `.to` then
    returns the very same tensor without copying; the demo reports that too.
    """
    target = pick_device(device)
    x = torch.zeros(megabytes * 1024 * 1024 // 4, dtype=torch.float32)

    start = time.perf_counter()
    y = x.to(target)
    if target.type != "cpu":
        # Accelerator calls return before the work is done. Without waiting for
        # the device, the timer would stop too early.
        torch.accelerator.synchronize()
    to_seconds = time.perf_counter() - start

    start = time.perf_counter()
    z = y.to("cpu")
    back_seconds = time.perf_counter() - start

    return {
        "target device": str(target),
        "megabytes": megabytes,
        "to(target) seconds": to_seconds,
        "back to cpu seconds": back_seconds,
        "to() returned the same object": y is x,  # True when no move was needed
        "round trip is exact": bool(torch.equal(x, z)),
        # .to can move and cast in one call.
        "x.to(target, dtype=float16).dtype": _name(x[:4].to(target, dtype=torch.float16).dtype),
    }


@demo("The meta device: shapes without data")
def meta_shapes(batch: int = 8, channels: int = 3, size: int = 224) -> dict[str, Any]:
    """Run a model on tensors that have a shape and dtype but no storage.

    Useful to learn the output shape or parameter count of a huge model without
    allocating it, and it is how tools load checkpoints lazily.
    """
    model = torch.nn.Sequential(
        torch.nn.Conv2d(channels, 16, kernel_size=7, stride=2, padding=3),
        torch.nn.MaxPool2d(3, stride=2, padding=1),
        torch.nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(32, 10),
    ).to("meta")  # parameters lose their data, keep their shapes
    x = torch.empty(batch, channels, size, size, device="meta")
    shapes = {}
    out = x
    for layer in model:
        out = layer(out)  # only shape inference runs; no arithmetic happens
        shapes[type(layer).__name__ + f" #{len(shapes)}"] = tuple(out.shape)
    real_bytes = batch * channels * size * size * 4
    return {
        "input": tuple(x.shape),
        "layer outputs": shapes,
        "x.device": str(x.device),
        "bytes a real input would need": real_bytes,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


@demo("Print options")
def print_options(
    precision: int = 2, sci_mode: bool = False, edgeitems: int = 2, linewidth: int = 80
) -> dict[str, str]:
    """How set_printoptions changes what `print(tensor)` shows (not what is stored)."""
    t = torch.tensor([[1.0, 1 / 3, 1234.5678], [1e-4, torch.pi, -2.5]])
    # Tensors with more than 1000 elements (the default `threshold`) are printed
    # summarised, showing `edgeitems` values at each end.
    long = torch.arange(2000.0)
    before = {"default: small tensor": str(t), "default: 2000 elements": str(long)}
    try:
        torch.set_printoptions(
            precision=precision, sci_mode=sci_mode, edgeitems=edgeitems, linewidth=linewidth
        )
        after = {"custom: small tensor": str(t), "custom: 2000 elements": str(long)}
    finally:
        torch.set_printoptions(profile="default")  # process-wide setting: always restore it
    return before | after


@demo("More constructors: like-functions, raw layouts, asarray and files")
def more_constructors(fill: float = 2.5) -> dict[str, Any]:
    """The constructors not in the gallery, each with the detail that trips people up."""
    ints = torch.arange(3)
    base = torch.arange(6.0).reshape(2, 3)
    array = np.arange(4.0)
    shared = torch.asarray(array)
    copied = torch.asarray(array, copy=True)
    # Changing the array afterwards shows which of the two shares its memory.
    array[0] = 99.0
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "values.bin"
        np.arange(5, dtype=np.float32).tofile(path)
        # from_file maps the file rather than reading it. With shared=False the
        # mapping is private: the tensor's own writes stay in memory, but it can
        # still see later changes to the file, so the values are copied out now.
        from_disk = torch.from_file(str(path), size=5, dtype=torch.float32).tolist()
        # shared=True maps the file: writes to the tensor land in the file.
        mapped = torch.from_file(str(path), shared=True, size=5, dtype=torch.float32)
        mapped[0] = 42.0
        del mapped
        written_back = float(np.fromfile(path, dtype=np.float32)[0])
    return {
        # *_like copies shape, dtype and device from its argument, including an
        # integer dtype: the fill value is then truncated, not promoted.
        f"full_like(int tensor, {fill})": torch.full_like(ints, fill).tolist(),
        "ones_like(int tensor).dtype": _name(torch.ones_like(ints).dtype),
        "empty_like(base): same shape, values undefined": tuple(torch.empty_like(base).shape),
        # empty_strided sets the memory layout directly; (1, 2) strides on a 2x3
        # tensor make it column-major, so it is not contiguous.
        "empty_strided((2, 3), (1, 2)).stride()": torch.empty_strided((2, 3), (1, 2)).stride(),
        # empty_permuted gives the logical shape, with dimensions laid out in memory
        # in the order given: (0, 2, 1) puts the last dimension before the middle one.
        "empty_permuted((2, 3, 4), (0, 2, 1)).stride()": torch.empty_permuted(
            (2, 3, 4), (0, 2, 1)
        ).stride(),
        # asarray follows the NumPy/array-API rule: share when possible, copy on request.
        "asarray(ndarray) sees the later change": shared[0].item() == 99.0,
        "asarray(ndarray, copy=True) sees it": copied[0].item() == 99.0,
        "asarray(tensor) is the same object": torch.asarray(base) is base,
        "scalar_tensor(3)": repr(torch.scalar_tensor(3)),
        "from_file(...) values": from_disk,
        "from_file(shared=True): file now starts with": written_back,
        "get_default_device()": str(torch.get_default_device()),
    }


@demo("Asking a tensor what it is: predicates")
def predicates() -> list[dict[str, Any]]:
    """The is_* functions, plus typename, on a few kinds of input."""
    with torch.inference_mode():
        inference = torch.ones(2)
    samples = {
        "float32 tensor": torch.ones(2),
        "uint8 tensor": torch.ones(2, dtype=torch.uint8),
        "complex64 tensor": torch.ones(2, dtype=torch.complex64),
        # Created under inference_mode: cheaper, but it can never join autograd.
        "inference tensor": inference,
    }
    rows = []
    for name, t in samples.items():
        rows.append(
            {
                "input": name,
                "is_floating_point": torch.is_floating_point(t),
                "is_complex": torch.is_complex(t),
                # Unsigned integer and bool dtypes are not signed.
                "is_signed": torch.is_signed(t),
                "is_inference": torch.is_inference(t),
                "is_same_size as ones(2)": torch.is_same_size(t, torch.ones(2)),
                # The legacy type name encodes dtype (and device for CUDA tensors).
                "typename": torch.typename(t),
            }
        )
    # is_nonzero only accepts one element; for more it raises, like bool(tensor).
    try:
        torch.is_nonzero(torch.ones(2))
        many = "no error"
    except RuntimeError as err:
        many = str(err)
    rows.append(
        {
            "input": "is_nonzero / is_storage",
            "is_floating_point": None,
            "is_complex": None,
            "is_signed": None,
            "is_inference": None,
            "is_same_size as ones(2)": None,
            "typename": f"is_nonzero(tensor([1.])) = {torch.is_nonzero(torch.tensor([1.0]))}; "
            f"with two elements: {many}; "
            f"is_storage(t.untyped_storage()) = {torch.is_storage(torch.ones(1).untyped_storage())}",
        }
    )
    return rows
