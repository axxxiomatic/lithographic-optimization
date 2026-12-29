"""MRC-коридор: моменты смеси, интервал, чувствительность, скрытые дефекты."""
import numpy as np
import pytest

from src.methods.mrc import (CorridorParams, composed_moments,
                             corridor_interval, find_hidden_defects,
                             fit_sensitivity)


def test_composed_moments_mixture():
    # Смесь 2/3 N(154,100) + 1/3 N(177,100)
    mu, sigma = composed_moments([154.0, 177.0], [10.0, 10.0],
                                 weights=[2 / 3, 1 / 3])
    assert mu == pytest.approx(161.667, abs=0.01)
    # дисперсия = 100 внутри + 117.56 между модами
    assert sigma == pytest.approx(14.75, abs=0.02)


def test_composed_moments_single_component():
    mu, sigma = composed_moments([100.0], [5.0])
    assert mu == 100.0 and sigma == pytest.approx(5.0)


def test_corridor_interval_symmetric():
    lo, hi = corridor_interval(160.0, 15.0, k=3.0)
    assert lo == pytest.approx(115.0)
    assert hi == pytest.approx(205.0)


def test_fit_sensitivity_recovers_slope():
    w = np.linspace(100.0, 600.0, 21)
    obs = w + (30.0 - 0.05 * w)          # delta(w) = 30 - 0.05*w
    r = fit_sensitivity(w, obs)
    assert r["slope"] == pytest.approx(-0.05, abs=0.01)
    assert r["intercept"] == pytest.approx(30.0, abs=1.0)
    assert r["residual_sigma_um"] < 0.1


def _defects(mask, dx_um=1.0):
    params = CorridorParams()
    try:
        return find_hidden_defects(mask, params=params, dx_um=dx_um)
    except TypeError:
        return find_hidden_defects(mask, params)


def test_hidden_isolated_speck_found():
    m = np.zeros((21, 21), bool)
    m[7:14, 7:14] = True
    m[2, 18] = True                      # изолированное зерно
    kinds = {d.get("kind", "") for d in _defects(m)}
    assert any("eros" in k or "speck" in k or "isolated" in k for k in kinds)


def test_hidden_bridge_found():
    m = np.zeros((21, 21), bool)
    m[7:14, 3:9] = True
    m[7:14, 11:17] = True                # зазор в 1 пиксель
    kinds = {d.get("kind", "") for d in _defects(m)}
    assert any("dil" in k or "bridge" in k or "gap" in k for k in kinds)


def test_clean_mask_no_defects():
    m = np.zeros((21, 21), bool)
    m[7:14, 7:14] = True
    assert _defects(m) == []