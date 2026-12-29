"""Суррогат: точность ядра, нормировка, дефокус, протокол OOD."""
import pytest
import torch

from src.core.optics import ProjectionOptics
from src.methods.surrogate import (GrayBoxLitho, SocsCore, dice_loss, loss_fn,
                                   ood_split)


@pytest.fixture(scope="module")
def optics():
    return ProjectionOptics(N=32, d_rho=0.1, NA=0.75, lam_nm=193.0,
                            kind="conventional", s_out=0.8)


@pytest.fixture(scope="module")
def core(optics):
    return SocsCore(optics.J, optics.P, Q=11)


def _mask(n=32):
    m = torch.zeros(1, 1, n, n, dtype=torch.float64)
    m[:, :, n // 4:3 * n // 4, n // 4:3 * n // 4] = 1.0
    return m


def test_buffers_double_precision(core):
    assert core.kappa.dtype == torch.float64
    assert core.phi.dtype == torch.complex128


def test_forward_shape_and_range(core):
    I = core(_mask(), 0.0)
    assert I.shape == (1, 1, 32, 32)
    assert torch.isfinite(I).all()
    assert float(I.min()) >= -1e-9


def test_open_frame_normalisation(core):
    # Открытая маска: интенсивность должна быть порядка единицы и слабо
    # зависеть от числа удерживаемых мод (нормировка не по сумме kappa).
    ones = torch.ones(1, 1, 32, 32, dtype=torch.float64)
    v = float(core(ones, 0.0).mean())
    assert 0.5 < v < 1.5


def test_defocus_not_silently_ignored(core):
    m = _mask()
    try:
        i0 = core(m, 0.0)
        i1 = core(m, 100.0)
    except (NotImplementedError, ValueError):
        return  # явный отказ лучше тихого игнорирования
    assert not torch.allclose(i0, i1, atol=1e-6)


def test_graybox_frozen_core_and_shape(core):
    model = GrayBoxLitho(core)
    assert not any(p.requires_grad for p in model.core.parameters())
    dose = torch.tensor([12.0])
    defocus = torch.tensor([0.0])
    out = model(_mask().float(), dose, defocus)
    assert out.shape == (1, 1, 32, 32)


def test_dice_loss_perfect_prediction():
    target = torch.tensor([[[[0.0, 1.0], [1.0, 0.0]]]])
    logits = torch.where(target > 0.5, 10.0, -10.0)
    assert float(dice_loss(logits, target)) < 0.02


def test_loss_fn_finite_nonnegative():
    logits = torch.randn(2, 1, 8, 8)
    target = (torch.rand(2, 1, 8, 8) > 0.5).float()
    v = float(loss_fn(logits, target))
    assert v >= 0.0


def test_ood_split_partitions():
    types = ["OPC_a", "rand", "OPC_b", "other"]
    s = ood_split(types)
    assert sorted(s["train"] + s["test_ood"]) == [0, 1, 2, 3]
    assert set(s["train"]) == {0, 2}