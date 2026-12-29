"""Векторный PSF: симметрия, компоненты, рост продольной доли с NA."""
import numpy as np
import pytest

from src.methods.vector_sensitivity import (scalar_psf, sensitivity_report,
                                            vector_psf)

LAM, NA = 193.0, 0.75


@pytest.fixture(scope="module")
def grid():
    ax = np.linspace(-600.0, 600.0, 121)
    return np.meshgrid(ax, ax)


def _total(vec):
    if isinstance(vec, dict):
        for k in ("total", "I", "intensity"):
            if k in vec:
                return np.asarray(vec[k], float)
        return sum(np.asarray(v, float) for v in vec.values())
    if isinstance(vec, (tuple, list)):
        return sum(np.asarray(v, float) for v in vec)
    return np.asarray(vec, float)


def test_scalar_psf_peak_at_center(grid):
    x, y = grid
    I = np.asarray(scalar_psf(x, y, lam_nm=LAM, NA=NA), float)
    c = I.shape[0] // 2
    assert I[c, c] == pytest.approx(I.max())
    assert I[c, c] > I[c, 0]
    assert I[c, c] > I[0, c]


def test_scalar_psf_radial_symmetry(grid):
    x, y = grid
    I = np.asarray(scalar_psf(x, y, lam_nm=LAM, NA=NA), float)
    assert np.allclose(I, I.T, atol=1e-9)


def test_vector_components_center_null(grid):
    x, y = grid
    vec = vector_psf(x, y, lam_nm=LAM, NA=NA)
    if isinstance(vec, (tuple, list)) and len(vec) == 3:
        _i0, i1, i2 = (np.asarray(v, float) for v in vec)
        c = i1.shape[0] // 2
        assert i1[c, c] < 1e-6 * max(i1.max(), 1e-30) + 1e-12
        assert i2[c, c] < 1e-6 * max(i2.max(), 1e-30) + 1e-12


def test_vector_total_nonnegative(grid):
    x, y = grid
    It = _total(vector_psf(x, y, lam_nm=LAM, NA=NA))
    assert (It >= 0).all()
    assert It.max() > 0


def _ratio(rep):
    for k in ("I2_I0_ratio", "i2_i0_ratio", "ratio_I2_I0", "longitudinal_ratio"):
        if k in rep:
            return float(rep[k])
    raise KeyError(f"нет ключа отношения в {sorted(rep)}")


def test_longitudinal_ratio_grows_with_na():
    lo = _ratio(sensitivity_report(lam_nm=LAM, NA=0.40))
    hi = _ratio(sensitivity_report(lam_nm=LAM, NA=0.95))
    assert hi > lo


def test_report_keys():
    rep = sensitivity_report(lam_nm=LAM, NA=NA)
    assert any("scalar" in k for k in rep)
    assert any("vector" in k for k in rep)