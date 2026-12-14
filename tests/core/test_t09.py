"""Check that core/09 shows what its comments claim about complex tensors."""

from __future__ import annotations

import math

import pytest
import torch

from torch_tour.core import t09_complex as topic
from torch_tour.training import history


def test_building_and_taking_apart():
    out = topic.complex_basics(re=3.0, im=4.0)
    assert out["dtype (follows the float32 default)"] == "complex64"
    assert out["bytes per element"] == 8
    assert out["from float64 parts"] == "complex128"
    assert out["abs(z)  (modulus)"] == 5.0
    assert torch.allclose(out["torch.polar(abs, angle)"], torch.tensor(3 + 4j))
    assert torch.allclose(out["sgn(z)"], torch.tensor(0.6 + 0.8j))
    assert out["z.item()"] == 3 + 4j
    # Writing through .imag changed the complex tensor.
    assert out["after writable.imag[0] = 0"].tolist() == [3 + 0j, 1j]
    assert out["sqrt(tensor(-1.0))"].isnan()
    assert out["sqrt(tensor(-1.0 + 0j))"] == 1j
    assert out["randn(complex64): var of real part"] == pytest.approx(0.5, abs=0.03)


def test_multiplication_rotates_and_scales():
    out = topic.complex_plane(modulus=2.0, angle_degrees=90.0)
    z, product = out["points"]["z"], out["points"]["z * w"]
    assert torch.allclose(product.abs(), 2 * z.abs())
    # A quarter turn maps x + iy to -y + ix, then the modulus doubles it.
    assert torch.allclose(product, 2 * torch.complex(-z.imag, z.real), atol=1e-6)
    mirrored = out["points"]["conj(z)"]
    assert torch.equal(mirrored.real, z.real) and torch.equal(mirrored.imag, -z.imag)
    assert not mirrored.is_conj()
    assert out["facts"]["angle(z * w) - angle(z) in degrees"].item() == pytest.approx(90.0)


def test_conjugate_bit():
    out = topic.lazy_conjugation()
    assert out["c.is_conj()"] is True and out["c shares z's memory"] is True
    assert out["c.resolve_conj().is_conj()"] is False
    assert out["resolve_conj shares memory"] is False
    assert out["torch.conj_physical(z).is_conj()"] is False
    assert out["torch.ones(2).conj().is_conj()"] is False
    assert out["m.mH.is_conj()  (matrix conjugate transpose)"] is True
    assert out["m.mT.is_conj()  (transpose only)"] is False
    # (1+2j).conj() is 1-2j; adding 1 in place gives 2-2j there, 2+2j in the original.
    assert out["z after z.conj().add_(1), z = 1+2j"].tolist() == [2 + 2j]
    assert out["c.numpy()"].startswith("RuntimeError: Can't call numpy()")
    assert out["c.imag.is_neg()"] is True and out["c.imag.resolve_neg().is_neg()"] is False
    assert out["c.imag"].tolist() == [-2.0, 1.0]


def test_real_views_share_memory():
    out = topic.real_views(rows=2, cols=3)
    assert out["view_as_real(z).shape, dtype"] == ((2, 3, 2), "float32")
    assert out["view_as_real shares memory"] and out["view_as_complex(pairs) shares memory"]
    assert out["z[0, 0] after pairs[0, 0, 1] = 0"].imag == 0
    assert out["z[0, 0] after pairs[0, 0, 1] = 0"].real == out["z[0, 0] before"].real
    relu = out["relu on both parts through the real view"]
    assert (relu.real >= 0).all() and (relu.imag >= 0).all()
    assert "last dimension of size 2" in out["view_as_complex(zeros(3, 3))"]
    assert "view_as_real(z.conj())" in out


def test_linear_algebra():
    out = topic.arithmetic_and_linalg(angle_degrees=60.0)
    assert out["torch.vdot(a, a)"] == 15 and out["torch.dot(a, a)"] == 5 - 2j
    assert out["torch.linalg.vector_norm(a) ** 2"].item() == pytest.approx(15.0)
    eigenvalues = out["eig(rotation).eigenvalues"]
    assert eigenvalues.is_complex() and torch.allclose(eigenvalues.abs(), torch.ones(2))
    assert sorted(out["their angles in degrees"].tolist()) == pytest.approx([-60.0, 60.0])
    assert not out["eigh(hermitian).eigenvalues"].is_complex()
    assert out["eigh(hermitian).eigenvalues"].tolist() == pytest.approx([1.0, 4.0], abs=1e-5)
    assert out["fft output dtype"] == "complex64"
    # At 180 degrees the rotation is -I and the eigenvalues are real again.
    flipped = topic.arithmetic_and_linalg(angle_degrees=180.0)["eig(rotation).eigenvalues"]
    assert torch.allclose(flipped.imag, torch.zeros(2), atol=1e-6)


@pytest.mark.parametrize(("re", "im"), [(0.7, -0.3), (-1.2, 0.5), (0.0, 2.0)])
def test_grad_is_dx_plus_i_dy(re, im):
    out = topic.wirtinger_gradient(re=re, im=im)
    assert out["they agree"] is True and out["equals 2 * z"] is True
    assert out["(z**2).backward() for complex output"].startswith("RuntimeError: grad can be")
    # For holomorphic f the vector-Jacobian product with 1 is conj(f'(z)).
    assert torch.allclose(out["grad(z**2, z, grad_outputs=1+0j)"], out["conj(2 * z)"])
    assert out["gradcheck on a complex128 input"] is True


def test_gradient_descent_on_a_complex_parameter():
    for name in ("SGD", "SGD with momentum", "Adam"):
        steps = list(topic.optimize_complex_parameter(steps=200, lr=0.1, optimizer=name))
        h = history(steps)
        assert h["loss"][-1] < 1e-3 < h["loss"][0], name
        assert complex(h["re"][-1], h["im"][-1]) == pytest.approx(0.5 + 1.5j, abs=0.05), name
    # Plain SGD on an isotropic loss moves straight at the target.
    h = history(list(topic.optimize_complex_parameter(steps=5, optimizer="SGD")))
    assert all(
        math.atan2(im, re) == pytest.approx(math.atan2(1.5, 0.5), abs=1e-3)
        for re, im in zip(h["re"], h["im"], strict=True)
    )


def test_optimizer_support_table():
    rows = {row["optimizer"]: row for row in topic.optimizer_support(steps=100)}
    assert rows["Adam"]["accepts complex"] and rows["SGD"]["accepts complex"]
    assert rows["LBFGS"]["accepts complex"]
    assert rows["SparseAdam"]["accepts complex"] is False
    assert rows["Adafactor"]["accepts complex"] is False
    assert "complex" in rows["Adafactor"]["error"]
    assert rows["SGD"]["w after 100 steps (target 0.5+1.5j)"] == pytest.approx(0.5 + 1.5j)


def test_serialization_keeps_dtype_and_lazy_bits():
    out = topic.serialization()
    assert out["dtype survives"] == "complex64"
    assert out["loaded conj.is_conj()"] is True
    assert out["loaded conj"].tolist() == [1 - 2j, 3 + 1j]
    assert out["z and conj share memory after load"] is True
    is_neg, values = out["loaded z.conj().imag: is_neg(), values"]
    assert is_neg is True and values.tolist() == [-2.0, 1.0]
    small, large = out["file bytes for 1000 complex64 / complex128"]
    assert large - small == 8000
    assert out["save({'z': z, 'real': z.real})"].startswith("RuntimeError: Cannot save multiple")
    assert out["save({'z': z, 'real': z.real.clone()})"].tolist() == [1.0, 3.0]


def test_unsupported_operations_table():
    rows = {row["operation"]: row for row in topic.unsupported_ops()}
    for name in (
        "z < z",
        "z.max()",
        "z.sort()",
        "torch.relu(z)",
        "torch.sign(z)",
        "f.mse_loss(z, z)",
    ):
        assert rows[name]["works"] is False, name
    for name in ("z == z", "z.abs()", "f.l1_loss(z, z)", "torch.randn_like(z)"):
        assert rows[name]["works"] is True, name
    assert rows["z.abs()"]["result dtype"] == "float32"
    assert rows["z.std()"]["result dtype"] == "float32"
    assert rows["nn.Linear(4, 2, dtype=complex64)(z)"]["result dtype"] == "complex64"
    assert rows["z.to(torch.float32)"]["works"] is True
    # Calling it twice must work: the cast warning is only raised once per process.
    assert len(topic.unsupported_ops()) == len(rows)
