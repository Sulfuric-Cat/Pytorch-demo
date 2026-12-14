"""core/09 · Complex numbers.

Signals, spectra and quantum states are complex-valued, and `torch.fft` hands
complex tensors to code that never asked for them. Complex tensors behave like
real ones in most ways; this topic is about the ways they do not: lazy
conjugation, real views of complex memory, which gradient autograd returns,
and the operations that have no complex meaning.

Docs: https://docs.pytorch.org/docs/2.15/complex_numbers.html
      https://docs.pytorch.org/docs/2.15/notes/autograd.html#autograd-for-complex-numbers
"""

from __future__ import annotations

import io
import time
import warnings
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn

from torch_tour.registry import Api, Topic, demo
from torch_tour.training import Step

TOPIC = Topic(
    id="core/09",
    title="Complex numbers",
    summary=(
        "Complex dtypes and how to build them, multiplication as rotation, the lazy "
        "conjugate bit, real views of complex memory, what .grad means for a complex "
        "parameter, and which operations refuse complex input."
    ),
    apis=(
        Api("torch.complex"),
        Api("torch.polar"),
        Api("torch.real"),
        Api("torch.imag"),
        Api("torch.abs"),
        Api("torch.angle"),
        Api("torch.sgn"),
        Api("torch.is_complex"),
        Api("torch.Tensor.real"),
        Api("torch.Tensor.imag"),
        Api("torch.conj"),
        Api("torch.is_conj"),
        Api("torch.resolve_conj"),
        Api("torch.conj_physical"),
        Api("torch.Tensor.is_conj"),
        Api("torch.Tensor.resolve_conj"),
        Api("torch.is_neg"),
        Api("torch.resolve_neg"),
        Api("torch.Tensor.resolve_neg"),
        Api("torch.adjoint"),
        Api("torch.Tensor.mH"),
        Api("torch.Tensor.H"),
        Api("torch.view_as_real"),
        Api("torch.view_as_complex"),
        Api("torch.vdot"),
        Api("torch.dot"),
        Api("torch.linalg.eig"),
        Api("torch.linalg.eigh"),
        Api("torch.linalg.svdvals"),
        Api("torch.linalg.det"),
        Api("torch.linalg.vector_norm"),
        Api("torch.fft.fft"),
        Api("torch.autograd.grad"),
        Api("torch.autograd.gradcheck"),
        Api("torch.optim.Adam"),
        Api("torch.optim.SGD"),
        Api("torch.save"),
        Api("torch.load"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/complex_numbers.html",
        "https://docs.pytorch.org/docs/2.15/notes/autograd.html#autograd-for-complex-numbers",
        "https://docs.pytorch.org/docs/2.15/generated/torch.view_as_real.html",
    ),
)


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


@demo("Complex dtypes and how to build them")
def complex_basics(re: float = 3.0, im: float = 4.0) -> dict[str, Any]:
    """Create the number re + im*j in several ways and take it apart again."""
    z = torch.tensor(complex(re, im))
    # torch.complex pairs two real tensors of the same dtype; polar takes
    # modulus and angle. Both give float32 -> complex64, float64 -> complex128.
    from_parts = torch.complex(torch.tensor(re), torch.tensor(im))
    from_polar = torch.polar(torch.abs(z), torch.angle(z))
    double = torch.complex(torch.tensor(re, dtype=torch.float64), torch.tensor(0.0).double())

    writable = torch.tensor([complex(re, im), 1j])
    # .real and .imag are views into the complex tensor's memory, not copies.
    writable.imag[0] = 0.0

    g = torch.Generator().manual_seed(0)
    noise = torch.randn(20000, dtype=torch.complex64, generator=g)
    return {
        "torch.tensor(complex(re, im))": z,
        "dtype (follows the float32 default)": _name(z.dtype),
        "bytes per element": z.element_size(),
        "torch.complex(re, im)": from_parts,
        "torch.polar(abs, angle)": from_polar,
        "from float64 parts": _name(double.dtype),
        "complex64.to_real(), float64.to_complex()": (
            _name(torch.complex64.to_real()),
            _name(torch.float64.to_complex()),
        ),
        "torch.is_complex(z)": torch.is_complex(z),
        "z.real, z.imag": (torch.real(z), torch.imag(z)),
        # abs and angle return real tensors.
        "abs(z)  (modulus)": torch.abs(z),
        "angle(z)  (radians)": torch.angle(z),
        # sgn is z / |z|: the point on the unit circle in z's direction.
        "sgn(z)": torch.sgn(z),
        "z.item()": z.item(),
        "after writable.imag[0] = 0": writable,
        # A Python complex scalar promotes a real tensor to complex.
        "(torch.ones(2) * 1j).dtype": _name((torch.ones(2) * 1j).dtype),
        # Real functions do not switch to complex results on their own.
        "sqrt(tensor(-1.0))": torch.sqrt(torch.tensor(-1.0)),
        "sqrt(tensor(-1.0 + 0j))": torch.sqrt(torch.tensor(-1.0 + 0j)),
        # Complex standard normal: total variance 1, half in each part.
        "randn(complex64): var of real part": round(noise.real.var().item(), 3),
        "randn(complex64): mean of |z|^2": round(noise.abs().pow(2).mean().item(), 3),
    }


@demo("The complex plane: multiplication rotates and scales")
def complex_plane(modulus: float = 0.8, angle_degrees: float = 60.0) -> dict[str, Any]:
    """Multiply a set of points by one complex number w, and conjugate them.

    Multiplying by w = r * exp(i * theta) multiplies every modulus by r and adds
    theta to every angle. Conjugation mirrors the plane in the real axis.
    """
    # An "L" shape, so that rotation and mirroring are easy to tell apart.
    points = torch.complex(
        torch.tensor([1.0, 1.0, 1.0, 1.0, 1.25, 1.5]),
        torch.tensor([0.75, 0.5, 0.25, 0.0, 0.0, 0.0]),
    )
    w = torch.polar(torch.tensor(modulus), torch.deg2rad(torch.tensor(angle_degrees)))
    product = points * w
    return {
        "w": w,
        "points": {"z": points, "z * w": product, "conj(z)": torch.conj(points).resolve_conj()},
        "facts": {
            "w": w,
            "|z * w| / |z|": (product.abs() / points.abs())[0],
            "angle(z * w) - angle(z) in degrees": torch.rad2deg(torch.angle(product / points)[0]),
            "angle(conj(z)) == -angle(z)": bool(
                torch.allclose(points.conj().angle(), -points.angle())
            ),
            # Euler's formula: exp(i * pi) = -1, up to float32 rounding.
            "exp(1j * pi)": torch.exp(1j * torch.tensor(torch.pi)),
        },
    }


@demo("Lazy conjugation: conj() is a view with a flag")
def lazy_conjugation() -> dict[str, Any]:
    """`conj()` copies nothing: it returns a view whose conjugate bit is set.

    Kernels read the bit and conjugate on the fly, so `x.conj() @ y` or `x.mH`
    cost no extra pass over memory. The price: the view aliases the original,
    and code that looks at raw memory must resolve the bit first.
    """
    z = torch.tensor([1 + 2j, 3 - 1j])
    c = z.conj()
    resolved = c.resolve_conj()
    physical = torch.conj_physical(z)
    out: dict[str, Any] = {
        "z": z,
        "c = z.conj()": c,
        "c.is_conj()": c.is_conj(),
        "c shares z's memory": c.data_ptr() == z.data_ptr(),
        # resolve_conj materializes the conjugate into new memory.
        "c.resolve_conj().is_conj()": torch.is_conj(resolved),
        "resolve_conj shares memory": torch.resolve_conj(c).data_ptr() == z.data_ptr(),
        # conj_physical always computes a new tensor (what conj did before 1.10).
        "torch.conj_physical(z).is_conj()": physical.is_conj(),
        "z.conj().conj().is_conj()": z.conj().conj().is_conj(),
        # The result of arithmetic is a fresh tensor without the bit.
        "(c * 2).is_conj()": (c * 2).is_conj(),
        # On a real tensor conj() has nothing to do and returns it unchanged.
        "torch.ones(2).conj().is_conj()": torch.ones(2).conj().is_conj(),
    }

    m = torch.tensor([[1 + 1j, 2 - 1j], [0 + 3j, 4 + 0j]])
    out |= {
        # Conjugate transposes are lazy in both the transpose and the conj.
        "m.mH.is_conj()  (matrix conjugate transpose)": m.mH.is_conj(),
        "m.H.is_conj()": m.H.is_conj(),
        "torch.adjoint(m) equals m.mH": bool(torch.equal(torch.adjoint(m), m.mH)),
        "m.mT.is_conj()  (transpose only)": m.mT.is_conj(),
    }

    # Pitfall: an in-place write to the view lands in the original's memory.
    alias_source = torch.tensor([1 + 2j])
    alias_source.conj().add_(1)
    out["z after z.conj().add_(1), z = 1+2j"] = alias_source

    # Pitfall: NumPy and view_as_real see raw memory and know no conjugate bit.
    try:
        c.numpy()
    except RuntimeError as err:
        out["c.numpy()"] = "RuntimeError: " + str(err)
    out["c.resolve_conj().numpy()"] = str(c.resolve_conj().numpy())

    # The same trick exists for negation: the imaginary part of a conjugated
    # view is the original imaginary part with a lazy minus sign.
    neg = c.imag
    out |= {
        "c.imag": neg,
        "c.imag.is_neg()": torch.is_neg(neg),
        "c.imag.resolve_neg().is_neg()": neg.resolve_neg().is_neg(),
        "torch.resolve_neg(c.imag)": torch.resolve_neg(neg),
    }
    return out


@demo("view_as_real and view_as_complex")
def real_views(rows: int = 2, cols: int = 3) -> dict[str, Any]:
    """See a complex tensor as real pairs, and the reverse, without copying.

    This is the bridge to code that only handles real tensors: view the data
    as (..., 2) floats, do the real work, view it back.
    """
    g = torch.Generator().manual_seed(0)
    z = torch.randn(rows, cols, dtype=torch.complex64, generator=g)
    pairs = torch.view_as_real(z)
    before = z[0, 0].clone()
    # Writing a real number changes the complex tensor: same memory.
    pairs[0, 0, 1] = 0.0

    back = torch.view_as_complex(pairs)

    # A real-only operation applied to both parts at once, e.g. the
    # "split ReLU" used by complex-valued networks. torch.relu(z) would raise.
    split_relu = torch.view_as_complex(torch.relu(torch.view_as_real(z)))

    out = {
        "z.shape, z.dtype": (tuple(z.shape), _name(z.dtype)),
        "view_as_real(z).shape, dtype": (tuple(pairs.shape), _name(pairs.dtype)),
        "z[0, 0] before": before,
        "z[0, 0] after pairs[0, 0, 1] = 0": z[0, 0].clone(),
        "view_as_real shares memory": pairs.data_ptr() == z.data_ptr(),
        "view_as_complex(pairs) shares memory": back.data_ptr() == z.data_ptr(),
        "z": z,
        "relu on both parts through the real view": split_relu,
    }
    try:
        # The last dimension must hold exactly (real, imaginary).
        torch.view_as_complex(torch.zeros(3, 3))
    except RuntimeError as err:
        out["view_as_complex(zeros(3, 3))"] = "RuntimeError: " + str(err)
    try:
        # A conjugated view has no memory that matches its values.
        torch.view_as_real(z.conj())
    except RuntimeError as err:
        out["view_as_real(z.conj())"] = "RuntimeError: " + str(err).split(".")[0]
    return out


@demo("Complex arithmetic and linear algebra")
def arithmetic_and_linalg(angle_degrees: float = 90.0) -> dict[str, Any]:
    """Where complex numbers appear in linear algebra, even from real input.

    `angle_degrees` sets a real rotation matrix: it has no real eigenvectors
    (no direction is left unchanged), so its eigenvalues are complex.
    """
    a = torch.tensor([1 + 2j, 3 - 1j])
    b = torch.tensor([2 - 1j, 1j])
    theta = torch.deg2rad(torch.tensor(angle_degrees))
    rotation = torch.stack(
        [torch.stack([theta.cos(), -theta.sin()]), torch.stack([theta.sin(), theta.cos()])]
    )
    # eig always returns complex tensors, because real matrices can need them.
    eigenvalues = torch.linalg.eig(rotation).eigenvalues

    # A Hermitian matrix (equal to its conjugate transpose) has real
    # eigenvalues; eigh exploits that and returns a real tensor.
    hermitian = torch.tensor([[2, 1 - 1j], [1 + 1j, 3]])
    spectrum = torch.fft.fft(torch.tensor([0.0, 1.0, 0.0, -1.0]))
    return {
        "a * b": a * b,
        "a / b": a / b,
        "a ** 2": a**2,
        "a.exp()": a.exp(),
        # dot multiplies as is; vdot conjugates its first argument, which is
        # the inner product whose value for (a, a) is the squared length.
        "torch.dot(a, a)": torch.dot(a, a),
        "torch.vdot(a, a)": torch.vdot(a, a),
        "torch.linalg.vector_norm(a) ** 2": torch.linalg.vector_norm(a) ** 2,
        "rotation matrix": rotation,
        "eig(rotation).eigenvalues": eigenvalues,
        "their angles in degrees": torch.rad2deg(eigenvalues.angle()),
        "hermitian == hermitian.mH": bool(torch.equal(hermitian, hermitian.mH)),
        "eigh(hermitian).eigenvalues": torch.linalg.eigh(hermitian).eigenvalues,
        "svdvals(hermitian)  (always real)": torch.linalg.svdvals(hermitian),
        "det(hermitian)": torch.linalg.det(hermitian),
        # The spectrum of a real signal is complex: here one sine period.
        "fft([0, 1, 0, -1])": spectrum,
        "fft output dtype": _name(spectrum.dtype),
    }


@demo("Complex autograd: what .grad holds")
def wirtinger_gradient(re: float = 0.7, im: float = -0.3) -> dict[str, Any]:
    """The gradient of a real loss with respect to a complex tensor z = x + iy.

    PyTorch stores dL/dx + i * dL/dy in `z.grad`, which is twice the conjugate
    Wirtinger derivative dL/d(conj z). That choice makes `z -= lr * z.grad`
    plain gradient descent on the two real numbers x and y, so real optimizers
    work unchanged. The demo checks it against finite differences.
    """

    def loss(z: torch.Tensor) -> torch.Tensor:
        # Real-valued but not holomorphic in z: it uses both z and conj(z).
        return ((z**2) * (1 + 1j)).real + (z.conj() * z * z).imag

    z = torch.tensor(complex(re, im), dtype=torch.complex128, requires_grad=True)
    loss(z).backward()

    # Finite differences along the real and the imaginary axis.
    eps = 1e-6
    with torch.no_grad():
        d_dx = (loss(z + eps) - loss(z - eps)) / (2 * eps)
        d_dy = (loss(z + 1j * eps) - loss(z - 1j * eps)) / (2 * eps)
    numeric = torch.complex(d_dx, d_dy)

    # The textbook case |z|^2 = x^2 + y^2: dL/dx = 2x, dL/dy = 2y, so grad = 2z.
    w = torch.tensor(complex(re, im), requires_grad=True)
    (w.abs() ** 2).backward()

    # A complex output has no single "the gradient": backward() refuses, and
    # autograd.grad needs the vector for the vector-Jacobian product. For a
    # holomorphic f with grad_outputs=1 the result is conj(f'(z)).
    h = torch.tensor(complex(re, im), requires_grad=True)
    square = h**2
    try:
        square.backward()
        implicit = "ran"
    except RuntimeError as err:
        implicit = "RuntimeError: " + str(err)
    (vjp,) = torch.autograd.grad(square, h, grad_outputs=torch.tensor(1 + 0j))

    probe = torch.randn(3, dtype=torch.complex128, requires_grad=True)
    return {
        "z": z.detach(),
        "z.grad from autograd": z.grad,
        "dL/dx + i dL/dy by finite differences": numeric,
        "they agree": bool(torch.allclose(z.grad, numeric, atol=1e-6)),
        "grad of |z|^2": w.grad,
        "equals 2 * z": bool(torch.allclose(w.grad, 2 * w.detach())),
        "(z**2).backward() for complex output": implicit,
        "grad(z**2, z, grad_outputs=1+0j)": vjp,
        "conj(2 * z)": (2 * h.detach()).conj().resolve_conj(),
        # gradcheck knows the convention and compares both real directions.
        "gradcheck on a complex128 input": torch.autograd.gradcheck(
            lambda t: (t * t.conj()).real.sum(), probe
        ),
    }


def _complex_optimizer(name: str, params: list[torch.Tensor], lr: float) -> torch.optim.Optimizer:
    if name == "SGD":
        return torch.optim.SGD(params, lr=lr)
    if name == "SGD with momentum":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    return torch.optim.Adam(params, lr=lr)


@demo("Optimizing a complex parameter", fast={"steps": 30})
def optimize_complex_parameter(
    steps: int = 60,
    lr: float = 0.1,
    optimizer: str = "SGD",
    target_re: float = 0.5,
    target_im: float = 1.5,
    writer: Any = None,
) -> Iterator[Step]:
    """Learn one complex weight w so that w * a matches b = target * a.

    The loss mean(|w*a - b|^2) is real, its gradient is the complex number
    from the previous demo, and a stock optimizer walks w across the complex
    plane. Each yielded step carries w's real and imaginary part in `metrics`.
    """
    g = torch.Generator().manual_seed(0)
    a = torch.randn(64, dtype=torch.complex64, generator=g)
    b = complex(target_re, target_im) * a
    w = nn.Parameter(torch.zeros((), dtype=torch.complex64))
    opt = _complex_optimizer(optimizer, [w], lr)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        opt.zero_grad()
        # mse_loss is not implemented for complex input, hence the explicit form.
        loss = (w * a - b).abs().pow(2).mean()
        loss.backward()
        # The loop is written out because training.fit computes a real-valued
        # gradient norm; vector_norm handles the complex gradient.
        norm = float(torch.linalg.vector_norm(w.grad))
        opt.step()
        record = Step(
            step=step,
            loss=loss.item(),
            lr=lr,
            grad_norm=norm,
            seconds=time.perf_counter() - start,
            metrics={"re": w.detach().real.item(), "im": w.detach().imag.item()},
        )
        if writer is not None:
            writer.add_scalar("train/loss", record.loss, step)
            writer.add_scalar("train/w_re", record.metrics["re"], step)
            writer.add_scalar("train/w_im", record.metrics["im"], step)
        yield record


@demo("Which optimizers accept complex parameters")
def optimizer_support(steps: int = 200) -> list[dict[str, Any]]:
    """Run each optimizer on |w - target|^2 for a complex w and report where it ends."""
    target = 0.5 + 1.5j
    rows = []
    for name in (
        "SGD",
        "Adam",
        "AdamW",
        "NAdam",
        "RAdam",
        "Adamax",
        "RMSprop",
        "Rprop",
        "Adagrad",
        "Adadelta",
        "ASGD",
        "LBFGS",
        "SparseAdam",
        "Adafactor",
    ):
        w = torch.zeros(2, dtype=torch.complex64, requires_grad=True)
        row: dict[str, Any] = {"optimizer": name}
        try:
            opt = getattr(torch.optim, name)([w], lr=0.1)

            def closure(opt=opt, w=w) -> torch.Tensor:
                opt.zero_grad()
                loss = (w - target).abs().pow(2).sum()
                loss.backward()
                return loss

            for _ in range(steps):
                # Every optimizer accepts a closure; LBFGS requires one.
                opt.step(closure)
            row |= {
                "accepts complex": True,
                f"w after {steps} steps (target 0.5+1.5j)": complex(
                    round(w[0].real.item(), 3), round(w[0].imag.item(), 3)
                ),
                "error": "",
            }
        except (RuntimeError, ValueError) as err:
            row |= {
                "accepts complex": False,
                f"w after {steps} steps (target 0.5+1.5j)": None,
                "error": str(err).split(": ")[-1],
            }
        rows.append(row)
    return rows


@demo("Saving and loading complex tensors")
def serialization() -> dict[str, Any]:
    """Round trips through `torch.save` / `torch.load`, including the lazy bits."""

    def round_trip(obj: Any) -> tuple[Any, int]:
        buffer = io.BytesIO()
        torch.save(obj, buffer)
        size = buffer.getbuffer().nbytes
        buffer.seek(0)
        return torch.load(buffer), size

    z = torch.tensor([1 + 2j, 3 - 1j])
    # complex tensors pass the default weights_only=True load.
    loaded, _ = round_trip({"z": z, "conj": z.conj()})
    neg, _ = round_trip(z.conj().imag)
    small, _ = round_trip(torch.zeros(1000, dtype=torch.complex64))
    _, bytes64 = round_trip(torch.zeros(1000, dtype=torch.complex64))
    _, bytes128 = round_trip(torch.zeros(1000, dtype=torch.complex128))

    out = {
        "loaded z": loaded["z"],
        "dtype survives": _name(loaded["z"].dtype),
        # The conjugate bit is saved as a flag, not resolved...
        "loaded conj.is_conj()": loaded["conj"].is_conj(),
        "loaded conj": loaded["conj"],
        # ...and the two tensors still share one storage after loading.
        "z and conj share memory after load": loaded["conj"].data_ptr() == loaded["z"].data_ptr(),
        "loaded z.conj().imag: is_neg(), values": (neg.is_neg(), neg),
        "file bytes for 1000 complex64 / complex128": (bytes64, bytes128),
        "loaded zeros dtype": _name(small.dtype),
    }
    try:
        # z.real is a float32 view of complex64 memory. The file format stores
        # each storage once with one element type, so this pair cannot be saved.
        round_trip({"z": z, "real": z.real})
    except RuntimeError as err:
        out["save({'z': z, 'real': z.real})"] = "RuntimeError: " + str(err)
    cloned, _ = round_trip({"z": z, "real": z.real.clone()})
    out["save({'z': z, 'real': z.real.clone()})"] = cloned["real"]
    return out


@demo("Operations that do not support complex tensors")
def unsupported_ops() -> list[dict[str, Any]]:
    """Try a range of operations on a complex64 tensor and report which run.

    Complex numbers have no ordering, so everything built on comparison (max,
    sort, clamp, ReLU) has no definition; other gaps are simply not implemented.
    """
    g = torch.Generator().manual_seed(0)
    z = torch.randn(4, dtype=torch.complex64, generator=g)
    f = nn.functional
    # (operation, callable, what to use instead when it fails)
    cases = [
        # --- need an ordering ---
        ("z < z", lambda: z < z, "compare z.abs() or the parts"),
        ("z.max()", lambda: z.max(), "z[z.abs().argmax()]"),
        ("z.sort()", lambda: z.sort(), "z[z.abs().argsort()]"),
        ("z.clamp(0, 1)", lambda: z.clamp(0, 1), "clamp view_as_real(z) or z.abs()"),
        ("torch.relu(z)", lambda: torch.relu(z), "relu on view_as_real(z)"),
        ("z.floor()", lambda: z.floor(), "floor on view_as_real(z)"),
        ("torch.sign(z)", lambda: torch.sign(z), "torch.sgn(z)"),
        ("z.median()", lambda: z.median(), ""),
        # --- not implemented for complex ---
        ("torch.softmax(z, 0)", lambda: torch.softmax(z, 0), ""),
        ("torch.erf(z)", lambda: torch.erf(z), ""),
        ("f.gelu(z)", lambda: f.gelu(z), ""),
        ("f.mse_loss(z, z)", lambda: f.mse_loss(z, z), "(a - b).abs().pow(2).mean()"),
        ("nn.LayerNorm(4, dtype=complex64)(z)", lambda: nn.LayerNorm(4, dtype=z.dtype)(z), ""),
        # --- supported ---
        ("z == z", lambda: z == z, ""),
        ("z.sum(), z.mean(), z.prod()", lambda: z.sum() + z.mean() + z.prod(), ""),
        ("z.abs()", lambda: z.abs(), ""),
        ("z.exp(), z.log(), z.sqrt()", lambda: z.exp() + z.log() + z.sqrt(), ""),
        ("torch.tanh(z), torch.sigmoid(z)", lambda: torch.tanh(z) + torch.sigmoid(z), ""),
        ("z.std()", lambda: z.std(), ""),
        ("f.l1_loss(z, z)", lambda: f.l1_loss(z, z), ""),
        ("nn.Linear(4, 2, dtype=complex64)(z)", lambda: nn.Linear(4, 2, dtype=z.dtype)(z), ""),
        ("f.dropout(z, 0.5)", lambda: f.dropout(z, 0.5), ""),
        ("torch.randn_like(z)", lambda: torch.randn_like(z), ""),
    ]
    rows = []
    for name, run, instead in cases:
        row = {"operation": name, "works": True, "result dtype": "", "error": "", "instead": ""}
        try:
            row["result dtype"] = _name(run().dtype)
        except (RuntimeError, TypeError, NotImplementedError) as err:
            row |= {"works": False, "error": type(err).__name__, "instead": instead}
        rows.append(row)
    # Casting to a real dtype is allowed but drops the imaginary part. PyTorch
    # warns about it only the first time in a process, so a later cast that
    # loses data is silent; the demo mutes the warning rather than rely on it.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        real = z.to(torch.float32)
    rows.append(
        {
            "operation": "z.to(torch.float32)",
            "works": bool(torch.equal(real, z.real)),
            "result dtype": _name(real.dtype),
            "error": "UserWarning (once per process): discards the imaginary part",
            "instead": "z.real, z.abs() or view_as_real(z), whichever is meant",
        }
    )
    return rows
